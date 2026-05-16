"""
evaluate.py — Ablation study evaluation: explained variance & collapse detection.

For each of the 3 architectures, projects all training trajectory embeddings
into the predicted voice embedding space (1280D) and computes:
  - PCA cumulative explained variance per dimension
  - Effective rank (entropy of normalized singular values)

Outputs:
  - results/ablation/comparison/cumulative_variance.png
  - results/ablation/comparison/variance_table.tex
  - results/ablation/comparison/evaluation_summary.csv

Run:
    uv run python -m joint_embedding_voice2traj.training.ablation_study.evaluate
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from joint_embedding_voice2traj.ml_tools.device_selection import select_torch_device
from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN
from joint_embedding_voice2traj.model.real_nvp import DirectionalRealNVP
from joint_embedding_voice2traj.training.ablation_study import config_ablation as cfg
from joint_embedding_voice2traj.training.ablation_study.data_loading import load_all_pairs
from joint_embedding_voice2traj.training.ablation_study.training_arch1 import ForwardRealNVP

# Consistent font sizes for paper / presentation use
_TFS  = 16   # title
_LFS  = 14   # axis labels
_LGFS = 12   # legend
_TKS  = 12   # tick labels


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _fix_actnorm(model: torch.nn.Module) -> None:
    """Force ActNorm initialized=True after checkpoint load to prevent re-init."""
    for module in model.modules():
        if hasattr(module, "initialized") and isinstance(module.initialized, bool):
            object.__setattr__(module, "initialized", True)


def load_arch0(device: torch.device) -> tuple[FFNN, DirectionalRealNVP]:
    """Baseline: FFNN traj projector + bijective voice RealNVP."""
    if not cfg.BASELINE_CONTRASTIVE_CKPT.exists():
        raise FileNotFoundError(f"Baseline contrastive checkpoint missing: {cfg.BASELINE_CONTRASTIVE_CKPT}")
    if not cfg.BASELINE_BIJECTIVE_CKPT.exists():
        raise FileNotFoundError(f"Baseline bijective checkpoint missing: {cfg.BASELINE_BIJECTIVE_CKPT}")

    cont_ckpt = torch.load(cfg.BASELINE_CONTRASTIVE_CKPT, map_location=device, weights_only=False)
    traj_proj = _ffnn_from_state_dict(cont_ckpt["traj_proj"], device)

    # Voice RealNVP (joint → voice)
    bij_ckpt = torch.load(cfg.BASELINE_BIJECTIVE_CKPT, map_location=device, weights_only=False)
    bij_cfg  = bij_ckpt.get("cfg", {})
    voice_nvp = DirectionalRealNVP(
        joint_dim=bij_cfg.get("JOINT_DIM", cfg.JOINT_DIM),
        emb_dim=bij_cfg.get("VOICE_DIM", cfg.VOICE_DIM),
        n_blocks=bij_cfg.get("N_BLOCKS", cfg.N_BLOCKS),
        hidden_dims=bij_cfg.get("HIDDEN_DIMS", cfg.HIDDEN_DIMS),
        use_actnorm=cfg.USE_ACTNORM,
        use_tanh=cfg.USE_TANH,
        scale_factor=cfg.SCALE_FACTOR,
        shift_factor=cfg.SHIFT_FACTOR,
    ).to(device)
    voice_nvp.load_state_dict(bij_ckpt["voice_realnvp"])
    _fix_actnorm(voice_nvp)
    voice_nvp.eval()

    return traj_proj, voice_nvp


def load_arch1(device: torch.device) -> tuple[ForwardRealNVP, ForwardRealNVP]:
    """
    Arch 1: RealNVP contrastive — ForwardRealNVP projectors.

    emb_to_joint uses forward_a_to_b (STABLE direction used during training).
    joint_to_emb uses forward_b_to_a (inverse, for retrieval only).
    """
    ckpt_path = cfg.ARCH1_CKPT_DIR / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Arch 1 checkpoint missing: {ckpt_path}\nRun training_arch1.py first.")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch_cfg = ckpt.get("cfg", {})

    nvp_kw = dict(
        n_blocks=arch_cfg.get("N_BLOCKS", cfg.N_BLOCKS),
        hidden_dims=arch_cfg.get("HIDDEN_DIMS", cfg.HIDDEN_DIMS),
        use_actnorm=cfg.USE_ACTNORM,
        use_tanh=cfg.USE_TANH,
        scale_factor=cfg.SCALE_FACTOR,
        shift_factor=cfg.SHIFT_FACTOR,
    )
    traj_nvp = ForwardRealNVP(
        emb_dim=arch_cfg.get("TRAJ_DIM", cfg.TRAJ_DIM),
        joint_dim=arch_cfg.get("JOINT_DIM", cfg.JOINT_DIM),
        **nvp_kw,
    ).to(device)
    voice_nvp = ForwardRealNVP(
        emb_dim=arch_cfg.get("VOICE_DIM", cfg.VOICE_DIM),
        joint_dim=arch_cfg.get("JOINT_DIM", cfg.JOINT_DIM),
        **nvp_kw,
    ).to(device)

    traj_nvp.load_state_dict(ckpt["traj_realnvp"])
    voice_nvp.load_state_dict(ckpt["voice_realnvp"])
    _fix_actnorm(traj_nvp); _fix_actnorm(voice_nvp)
    traj_nvp.eval(); voice_nvp.eval()

    return traj_nvp, voice_nvp


def load_arch2(device: torch.device) -> DirectionalRealNVP:
    """Arch 2: single RealNVP traj ↔ voice."""
    ckpt_path = cfg.ARCH2_CKPT_DIR / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Arch 2 checkpoint missing: {ckpt_path}\nRun training_arch2.py first.")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch_cfg = ckpt.get("cfg", {})

    nvp = DirectionalRealNVP(
        joint_dim=arch_cfg.get("TRAJ_DIM", cfg.TRAJ_DIM),
        emb_dim=arch_cfg.get("VOICE_DIM", cfg.VOICE_DIM),
        n_blocks=arch_cfg.get("N_BLOCKS", cfg.N_BLOCKS),
        hidden_dims=arch_cfg.get("HIDDEN_DIMS", cfg.HIDDEN_DIMS),
        use_actnorm=cfg.USE_ACTNORM,
        use_tanh=cfg.USE_TANH,
        scale_factor=cfg.SCALE_FACTOR,
        shift_factor=cfg.SHIFT_FACTOR,
    ).to(device)
    nvp.load_state_dict(ckpt["realnvp"])
    _fix_actnorm(nvp)
    nvp.eval()
    return nvp


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_voice_arch0(
    traj_np: np.ndarray,           # (N, TRAJ_DIM)
    traj_proj: FFNN,
    voice_nvp: DirectionalRealNVP,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:                   # (N, VOICE_DIM)
    traj_t = torch.from_numpy(traj_np)
    results = []
    for i in range(0, len(traj_t), batch_size):
        batch = traj_t[i:i+batch_size].to(device)
        joint = traj_proj(batch)
        voice = voice_nvp.joint_to_emb(joint)
        results.append(voice.cpu().numpy())
    return np.concatenate(results, axis=0)


@torch.no_grad()
def predict_voice_arch1(
    traj_np: np.ndarray,
    traj_nvp: DirectionalRealNVP,
    voice_nvp: DirectionalRealNVP,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    traj_t = torch.from_numpy(traj_np)
    results = []
    for i in range(0, len(traj_t), batch_size):
        batch = traj_t[i:i+batch_size].to(device)
        joint = traj_nvp.emb_to_joint(batch)
        voice = voice_nvp.joint_to_emb(joint)
        results.append(voice.cpu().numpy())
    return np.concatenate(results, axis=0)


@torch.no_grad()
def predict_voice_arch2(
    traj_np: np.ndarray,
    nvp: DirectionalRealNVP,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    traj_t = torch.from_numpy(traj_np)
    results = []
    for i in range(0, len(traj_t), batch_size):
        batch = traj_t[i:i+batch_size].to(device)
        voice = nvp.joint_to_emb(batch)   # traj → voice
        results.append(voice.cpu().numpy())
    return np.concatenate(results, axis=0)


# ---------------------------------------------------------------------------
# PCA & explained variance
# ---------------------------------------------------------------------------

def pca_explained_variance(X: np.ndarray) -> np.ndarray:
    """
    Compute cumulative explained variance ratio via SVD.

    Returns:
        cumvar : (min(N, D),) float array — cumulative explained variance ratio
    """
    X_c  = X - X.mean(axis=0, keepdims=True)
    # Use full SVD on smaller dimension
    _, s, _ = np.linalg.svd(X_c, full_matrices=False)
    var      = s ** 2
    cumvar   = np.cumsum(var) / var.sum()
    return cumvar


def effective_rank(X: np.ndarray) -> float:
    """
    Effective rank via entropy of normalised singular values.

    Roy & Vetterli (2007): eff_rank = exp(H(p)) where p_i = s_i / sum(s).
    Higher value → more dimensions are actively used → less collapse.
    """
    X_c = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(X_c, full_matrices=False)
    s = s[s > 1e-12]
    p = s / s.sum()
    entropy = -np.sum(p * np.log(p + 1e-30))
    return float(np.exp(entropy))


def dims_for_threshold(cumvar: np.ndarray, threshold: float) -> int:
    """Number of PCA dims needed to explain >= threshold of variance."""
    idx = np.searchsorted(cumvar, threshold)
    return int(idx) + 1


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_cumulative_variance(
    cumvars: dict[str, np.ndarray],
    out:     Path,
) -> None:
    colors = {
        "Arch 0 — FFNN + RealNVP (baseline)": "#e63946",
        "Arch 1 — RealNVP contrastive":        "#457b9d",
        "Arch 2 — Single RealNVP (direct)":    "#2a9d8f",
    }
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Cumulative Explained Variance — Predicted Voice Embeddings (1280D)", fontsize=13)

    for ax_idx, (ax, xlim) in enumerate(zip(axes, [100, 1280])):
        for name, cumvar in cumvars.items():
            dims = np.arange(1, len(cumvar) + 1)
            mask = dims <= xlim
            ax.plot(dims[mask], cumvar[mask] * 100,
                    color=colors[name], lw=2, label=name)

        # Collapse reference lines
        for thresh, ls in [(0.50, ":"), (0.90, "--"), (0.99, "-.")]:
            ax.axhline(thresh * 100, color="gray", ls=ls, lw=0.8, alpha=0.6,
                       label=f"{int(thresh*100)}%" if ax_idx == 0 else None)

        ax.set_xlabel("Number of PCA components")
        ax.set_ylabel("Cumulative explained variance (%)")
        ax.set_title(f"First {xlim} components")
        ax.set_xlim(1, xlim)
        ax.set_ylim(0, 101)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def plot_per_dim_variance(
    cumvars: dict[str, np.ndarray],
    out:     Path,
) -> None:
    """Bar-style plot of variance per individual PCA dimension (first 50)."""
    colors = ["#e63946", "#457b9d", "#2a9d8f"]
    fig, ax = plt.subplots(figsize=(14, 5))
    names = list(cumvars.keys())
    n_show = 50
    width = 0.27
    xs = np.arange(n_show)

    for i, (name, cumvar) in enumerate(cumvars.items()):
        per_dim = np.diff(cumvar, prepend=0)[:n_show] * 100
        ax.bar(xs + i * width, per_dim, width=width, color=colors[i], alpha=0.8, label=name)

    ax.set_xlabel("PCA dimension index (1-indexed)")
    ax.set_ylabel("Variance explained per component (%)")
    ax.set_title("Per-dimension variance (first 50 components)")
    ax.set_xticks(xs + width)
    ax.set_xticklabels(np.arange(1, n_show + 1), fontsize=6)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# LaTeX table
# ---------------------------------------------------------------------------

_THRESHOLDS = [0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
_ROW_DIMS   = [1, 5, 10, 20, 50, 100, 200, 500, 1000]

def generate_latex_table(
    cumvars:       dict[str, np.ndarray],
    eff_ranks:     dict[str, float],
    out:           Path,
) -> None:
    """
    Two-part LaTeX table:
      Part A: % variance explained at N = 1, 5, 10, 20, 50, 100, 200, 500, 1000 dims
      Part B: # dims needed for 10/25/50/75/90/99% threshold
    """
    arch_names = list(cumvars.keys())
    short = {
        "Arch 0 — FFNN + RealNVP (baseline)": r"\textbf{Arch 0} (FFNN + RealNVP)",
        "Arch 1 — RealNVP contrastive":        r"\textbf{Arch 1} (RealNVP contrastive)",
        "Arch 2 — Single RealNVP (direct)":    r"\textbf{Arch 2} (Single RealNVP)",
    }

    lines: list[str] = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(r"\caption{Variance expliquée cumulée par dimension PCA (embeddings voix prédits, 1280D). "
                 r"Une saturation rapide indique un effondrement de représentation.}")
    lines.append(r"\label{tab:ablation_variance}")
    lines.append(r"\small")

    # Part A: variance at fixed N dims
    col_spec = "l" + "r" * len(_ROW_DIMS)
    lines.append(r"\begin{tabular}{" + col_spec + r"}")
    lines.append(r"\toprule")
    header_cols = " & ".join([f"$N={d}$" for d in _ROW_DIMS])
    lines.append(r"Architecture & " + header_cols + r" \\")
    lines.append(r"\midrule")

    for name in arch_names:
        cumvar = cumvars[name]
        vals = []
        for d in _ROW_DIMS:
            idx = min(d, len(cumvar)) - 1
            vals.append(f"{cumvar[idx]*100:.1f}\\%")
        lines.append(short[name] + " & " + " & ".join(vals) + r" \\")

    lines.append(r"\midrule")
    # Effective rank row
    er_vals = " & ".join([f"{eff_ranks[n]:.1f}" for n in arch_names])
    lines.append(r"\multicolumn{1}{l}{\textit{Effective rank}} & \multicolumn{"
                 + str(len(_ROW_DIMS)) + r"}{c}{\textit{"
                 + er_vals + r"}} \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\vspace{0.8em}")

    # Part B: dims needed per threshold
    col_spec2 = "l" + "r" * len(_THRESHOLDS)
    lines.append(r"\begin{tabular}{" + col_spec2 + r"}")
    lines.append(r"\toprule")
    thresh_cols = " & ".join([f"{int(t*100)}\\%" for t in _THRESHOLDS])
    lines.append(r"Architecture & \multicolumn{" + str(len(_THRESHOLDS))
                 + r"}{c}{Nombre de composantes pour atteindre} \\")
    lines.append(r"\cmidrule(lr){2-" + str(len(_THRESHOLDS)+1) + r"}")
    lines.append(r" & " + thresh_cols + r" \\")
    lines.append(r"\midrule")

    for name in arch_names:
        cumvar = cumvars[name]
        vals = [str(dims_for_threshold(cumvar, t)) for t in _THRESHOLDS]
        lines.append(short[name] + " & " + " & ".join(vals) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# CSV summary
# ---------------------------------------------------------------------------

def save_csv_summary(
    cumvars:   dict[str, np.ndarray],
    eff_ranks: dict[str, float],
    out:       Path,
) -> None:
    import csv
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, cumvar in cumvars.items():
        row = {"architecture": name, "effective_rank": f"{eff_ranks[name]:.2f}"}
        for d in _ROW_DIMS:
            idx = min(d, len(cumvar)) - 1
            row[f"var_at_{d}dims"] = f"{cumvar[idx]*100:.2f}"
        for t in _THRESHOLDS:
            row[f"dims_for_{int(t*100)}pct"] = dims_for_threshold(cumvar, t)
        rows.append(row)

    fieldnames = list(rows[0].keys())
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Raw per-dimension variance analysis (no PCA)
# ---------------------------------------------------------------------------

def _ffnn_from_state_dict(state_dict: dict, device: torch.device) -> FFNN:
    """Instantiate an FFNN from its state_dict by inferring dims from weight shapes.

    Handles both 'net.*' and 'layers.*' prefixes, and auto-detects whether a
    Dropout layer is present (second Linear at index 3 vs 2).
    """
    prefix = "net" if any(k.startswith("net.") for k in state_dict) else "layers"
    first_w = state_dict[f"{prefix}.0.weight"]
    weight_keys = sorted(
        (k for k in state_dict if k.startswith(prefix) and k.endswith(".weight")),
        key=lambda k: int(k.split(".")[1]),
    )
    last_w = state_dict[weight_keys[-1]]
    last_idx = int(weight_keys[-1].split(".")[1])
    # If second Linear is at index 3, a Dropout sits at index 2 → dropout > 0
    has_dropout = last_idx >= 3
    model = FFNN(
        input_dim=int(first_w.shape[1]),
        output_dim=int(last_w.shape[0]),
        hidden_dims=[int(first_w.shape[0])],
        dropout=0.1 if has_dropout else 0.0,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _load_both_ffnn_projectors(device: torch.device) -> tuple[FFNN, FFNN]:
    """Load voice + traj FFNN projectors from the baseline contrastive checkpoint."""
    if not cfg.BASELINE_CONTRASTIVE_CKPT.exists():
        raise FileNotFoundError(f"Missing: {cfg.BASELINE_CONTRASTIVE_CKPT}")
    ckpt = torch.load(cfg.BASELINE_CONTRASTIVE_CKPT, map_location=device, weights_only=False)
    voice_proj = _ffnn_from_state_dict(ckpt["voice_proj"], device)
    traj_proj  = _ffnn_from_state_dict(ckpt["traj_proj"],  device)
    return voice_proj, traj_proj


@torch.no_grad()
def _project_ffnn(emb_np: np.ndarray, model: FFNN, device: torch.device,
                  batch_size: int = 512) -> np.ndarray:
    t, out = torch.from_numpy(emb_np), []
    for i in range(0, len(t), batch_size):
        out.append(model(t[i:i + batch_size].to(device)).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def _project_emb_to_joint(emb_np: np.ndarray, nvp, device: torch.device,
                           batch_size: int = 512) -> np.ndarray:
    t, out = torch.from_numpy(emb_np), []
    for i in range(0, len(t), batch_size):
        out.append(nvp.emb_to_joint(t[i:i + batch_size].to(device)).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def _project_joint_to_emb(joint_np: np.ndarray, nvp, device: torch.device,
                           batch_size: int = 512) -> np.ndarray:
    t, out = torch.from_numpy(joint_np), []
    for i in range(0, len(t), batch_size):
        out.append(nvp.joint_to_emb(t[i:i + batch_size].to(device)).cpu().numpy())
    return np.concatenate(out, axis=0)


def _dim_variance_sorted(X: np.ndarray) -> np.ndarray:
    """Per-dimension variance, sorted descending."""
    return np.sort(X.var(axis=0))[::-1].copy()


def plot_raw_dim_variance_subplots(
    voice_all: np.ndarray,
    traj_all:  np.ndarray,
    device:    torch.device,
    out:       Path,
) -> None:
    """
    3×1 subplots — per-dimension variance (raw, no PCA), sorted max→min.

    Subplot 1 — Arch 0 (FFNN + RealNVP): voice and traj projected to joint space (1024D)
    Subplot 2 — Arch 1 (RealNVP contrastive): voice and traj projected to joint space (1024D)
    Subplot 3 — Arch 2 (Direct RealNVP): voice→traj embedding (1792D) / traj→voice (1280D)

    Same color per architecture; solid = voice origin, dashed = traj origin.
    """
    COLORS = {0: "#e63946", 1: "#457b9d", 2: "#2a9d8f"}
    TITLES = [
        "Arch 0 — FFNN + RealNVP (baseline): joint space (1024D)",
        "Arch 1 — RealNVP contrastive: joint space (1024D)",
        "Arch 2 — Direct RealNVP: traj emb (voice→traj, 1792D) / voice emb (traj→voice, 1280D)",
    ]

    fig, axes = plt.subplots(3, 1, figsize=(14, 15), constrained_layout=True)

    # ---- Arch 0 ----
    ax = axes[0]
    try:
        voice_proj, traj_proj = _load_both_ffnn_projectors(device)
        v_var = _dim_variance_sorted(_project_ffnn(voice_all, voice_proj, device))
        t_var = _dim_variance_sorted(_project_ffnn(traj_all,  traj_proj,  device))
        ax.plot(np.arange(1, len(v_var) + 1), v_var,
                color=COLORS[0], lw=2, ls="-",  label="Voice → joint (FFNN)")
        ax.plot(np.arange(1, len(t_var) + 1), t_var,
                color=COLORS[0], lw=2, ls="--", label="Traj → joint (FFNN)")
    except FileNotFoundError as e:
        ax.text(0.5, 0.5, f"Not available:\n{e}", transform=ax.transAxes,
                ha="center", va="center", fontsize=10)
    ax.set_title(TITLES[0], fontsize=_TFS)
    ax.set_xlabel("Dimension rank (sorted by decreasing variance)", fontsize=_LFS)
    ax.set_ylabel("Variance [-]", fontsize=_LFS)
    ax.tick_params(labelsize=_TKS)
    ax.legend(fontsize=_LGFS)
    ax.grid(True, alpha=0.3)

    # ---- Arch 1 ----
    ax = axes[1]
    try:
        traj_nvp, voice_nvp = load_arch1(device)
        v_var = _dim_variance_sorted(_project_emb_to_joint(voice_all, voice_nvp, device))
        t_var = _dim_variance_sorted(_project_emb_to_joint(traj_all,  traj_nvp,  device))
        ax.plot(np.arange(1, len(v_var) + 1), v_var,
                color=COLORS[1], lw=2, ls="-",  label="Voice → joint (RealNVP)")
        ax.plot(np.arange(1, len(t_var) + 1), t_var,
                color=COLORS[1], lw=2, ls="--", label="Traj → joint (RealNVP)")
    except FileNotFoundError as e:
        ax.text(0.5, 0.5, f"Not available:\n{e}", transform=ax.transAxes,
                ha="center", va="center", fontsize=10)
    ax.set_title(TITLES[1], fontsize=_TFS)
    ax.set_xlabel("Dimension rank (sorted by decreasing variance)", fontsize=_LFS)
    ax.set_ylabel("Variance [-]", fontsize=_LFS)
    ax.tick_params(labelsize=_TKS)
    ax.legend(fontsize=_LGFS)
    ax.grid(True, alpha=0.3)

    # ---- Arch 2 ----
    ax = axes[2]
    try:
        nvp = load_arch2(device)
        # voice → traj space (emb=voice, joint=traj in DirectionalRealNVP for arch2)
        vt_var = _dim_variance_sorted(_project_emb_to_joint(voice_all, nvp, device))
        # traj → voice space
        tv_var = _dim_variance_sorted(_project_joint_to_emb(traj_all,  nvp, device))
        ax.plot(np.arange(1, len(vt_var) + 1), vt_var,
                color=COLORS[2], lw=2, ls="-",  label="Voice → traj embedding (1792D)")
        ax.plot(np.arange(1, len(tv_var) + 1), tv_var,
                color=COLORS[2], lw=2, ls="--", label="Traj → voice embedding (1280D)")
    except FileNotFoundError as e:
        ax.text(0.5, 0.5, f"Not available:\n{e}", transform=ax.transAxes,
                ha="center", va="center", fontsize=10)
    ax.set_title(TITLES[2], fontsize=_TFS)
    ax.set_xlabel("Dimension rank (sorted by decreasing variance)", fontsize=_LFS)
    ax.set_ylabel("Variance [-]", fontsize=_LFS)
    ax.tick_params(labelsize=_TKS)
    ax.legend(fontsize=_LGFS)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Per-dimension variance (raw, no PCA) — sorted by decreasing variance",
        fontsize=_TFS,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate() -> None:
    device = select_torch_device("cuda")
    out_dir = cfg.EVAL_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    print("Loading paired embeddings ...")
    voice_all, traj_all = load_all_pairs(
        cfg.TOWERS, cfg.VOICE_EMBEDDING_DIR, cfg.TRAJ_EMBEDDING_DIR, cfg.VOICE_MODEL,
    )

    cumvars:   dict[str, np.ndarray] = {}
    eff_ranks: dict[str, float]      = {}

    # --- Arch 0 (baseline) ---
    print("\n[Arch 0] Loading baseline (FFNN + RealNVP) ...")
    try:
        traj_proj, voice_nvp = load_arch0(device)
        voice_pred_0 = predict_voice_arch0(traj_all, traj_proj, voice_nvp, device)
        print(f"  Predicted voice shape: {voice_pred_0.shape}")
        cumvar_0 = pca_explained_variance(voice_pred_0)
        er_0     = effective_rank(voice_pred_0)
        cumvars["Arch 0 — FFNN + RealNVP (baseline)"]   = cumvar_0
        eff_ranks["Arch 0 — FFNN + RealNVP (baseline)"] = er_0
        print(f"  Effective rank: {er_0:.2f}  |  dims for 90%: {dims_for_threshold(cumvar_0, 0.9)}")
    except FileNotFoundError as e:
        print(f"  SKIP: {e}")

    # --- Arch 1 (RealNVP contrastive) ---
    print("\n[Arch 1] Loading RealNVP contrastive ...")
    try:
        traj_nvp, voice_nvp = load_arch1(device)
        voice_pred_1 = predict_voice_arch1(traj_all, traj_nvp, voice_nvp, device)
        print(f"  Predicted voice shape: {voice_pred_1.shape}")
        cumvar_1 = pca_explained_variance(voice_pred_1)
        er_1     = effective_rank(voice_pred_1)
        cumvars["Arch 1 — RealNVP contrastive"]   = cumvar_1
        eff_ranks["Arch 1 — RealNVP contrastive"] = er_1
        print(f"  Effective rank: {er_1:.2f}  |  dims for 90%: {dims_for_threshold(cumvar_1, 0.9)}")
    except FileNotFoundError as e:
        print(f"  SKIP: {e}")

    # --- Arch 2 (single RealNVP) ---
    print("\n[Arch 2] Loading single RealNVP ...")
    try:
        nvp = load_arch2(device)
        voice_pred_2 = predict_voice_arch2(traj_all, nvp, device)
        print(f"  Predicted voice shape: {voice_pred_2.shape}")
        cumvar_2 = pca_explained_variance(voice_pred_2)
        er_2     = effective_rank(voice_pred_2)
        cumvars["Arch 2 — Single RealNVP (direct)"]   = cumvar_2
        eff_ranks["Arch 2 — Single RealNVP (direct)"] = er_2
        print(f"  Effective rank: {er_2:.2f}  |  dims for 90%: {dims_for_threshold(cumvar_2, 0.9)}")
    except FileNotFoundError as e:
        print(f"  SKIP: {e}")

    if not cumvars:
        print("\nNo architectures could be loaded. Train the models first.")
        return

    print(f"\nGenerating outputs in {out_dir} ...")
    plot_cumulative_variance(cumvars, out_dir / "cumulative_variance.png")
    plot_per_dim_variance(cumvars, out_dir / "per_dim_variance.png")
    plot_raw_dim_variance_subplots(
        voice_all, traj_all, device,
        out_dir / "raw_dim_variance.png",
    )
    generate_latex_table(cumvars, eff_ranks, out_dir / "variance_table.tex")
    save_csv_summary(cumvars, eff_ranks, out_dir / "evaluation_summary.csv")

    print("\n=== Summary ===")
    for name in cumvars:
        cv  = cumvars[name]
        er  = eff_ranks[name]
        d90 = dims_for_threshold(cv, 0.90)
        d99 = dims_for_threshold(cv, 0.99)
        print(f"  {name}")
        print(f"    Effective rank: {er:.1f}  |  dims@90%: {d90}  |  dims@99%: {d99}")

    print("\nDone.")


if __name__ == "__main__":
    evaluate()
