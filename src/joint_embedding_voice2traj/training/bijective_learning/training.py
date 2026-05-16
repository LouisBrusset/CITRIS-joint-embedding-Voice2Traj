"""
training.py — Bijective RealNVP training for voice ↔ trajectory mapping.

Two RealNVP models are trained simultaneously:
  voice_realnvp : dim_a=JOINT(2048) → dim_b=VOICE(1280)
  traj_realnvp  : dim_a=JOINT(2048) → dim_b=TRAJ(1792)

The flow always works at model_dim = JOINT_DIM = 2048.  Defining dim_a as
the larger space avoids zero-padding on the INPUT side of the coupling layers,
keeping conditioner MLPs fully informed at every step.

  joint_to_emb : joint → emb  (generation / synthesis direction)
  emb_to_joint : emb   → joint  ← used for cross-modal loss & inference

Loss per batch
--------------
  L = L_voice_recon + L_traj_recon + λ_cross * L_cross

  L_voice_recon   BijectiveReconstructionLoss on (joint, voice_emb) pairs
                    fwd = MSE(joint→voice_pred, voice_target)
                    bwd = MSE(voice→joint_pred, joint_target)
  L_traj_recon    BijectiveReconstructionLoss on (joint, traj_emb) pairs
  L_cross         MSE( voice_realnvp.emb_to_joint(voice_emb),
                       traj_realnvp.emb_to_joint(traj_emb)  )
                  for REAL PAIRED samples only — forces both RealNVPs to agree
                  in the joint space, making voice → joint → traj coherent.

Figures saved
-------------
  loss_curves.png              total / voice / traj / cross losses (train + val)
  loss_directions.png          fwd (joint→emb) vs bwd (emb→joint) per modality
  joint_alignment.png          cosine similarity between voice & traj in joint space
  reconstruction_scatter.png   PCA-2D: true joint vs RealNVP-predicted joint
  learning_rate.png            LR schedule
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset, random_split
from tqdm import tqdm

from joint_embedding_voice2traj.ml_tools.device_selection import select_torch_device
from joint_embedding_voice2traj.ml_tools.random_seeds_setting import seed_everything
from joint_embedding_voice2traj.ml_tools.train_callbacks import (
    CSVLogger,
    EarlyStopping,
    ReduceLROnPlateau,
)
from joint_embedding_voice2traj.model.real_nvp import (
    BijectiveReconstructionLoss,
    DirectionalRealNVP,
)
from joint_embedding_voice2traj.training.bijective_learning.config_bijective import (
    BijectiveConfig,
)
from joint_embedding_voice2traj.training.bijective_learning.create_synthetic_data import (
    create_bijective_dataset,
    load_contrastive_projectors,
    load_real_pairs,
    print_dataset_stats,
    project_through_ffnn,
)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

# Consistent font sizes for paper / presentation use
_TFS  = 16   # title
_LFS  = 14   # axis labels
_LGFS = 12   # legend
_TKS  = 12   # tick labels


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(history: dict, out: Path, suffix: str = "") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ep = range(1, len(history["train_total"]) + 1)

    # Left: total + per-modality reconstruction
    ax = axes[0]
    ax.plot(ep, history["train_total"],  "k-",  lw=2, label="Train total")
    ax.plot(ep, history["val_total"],    "k--", lw=2, label="Val total")
    ax.plot(ep, history["train_voice"],  color="#e63946", lw=1.5, label="Train voice recon")
    ax.plot(ep, history["val_voice"],    color="#e63946", lw=1.5, ls="--", label="Val voice recon")
    ax.plot(ep, history["train_traj"],   color="#457b9d", lw=1.5, label="Train traj recon")
    ax.plot(ep, history["val_traj"],     color="#457b9d", lw=1.5, ls="--", label="Val traj recon")
    ax.set_xlabel("Epoch", fontsize=_LFS)
    ax.set_ylabel("MSE [-]", fontsize=_LFS)
    ax.set_title("Bijective reconstruction — Train / Val", fontsize=_TFS)
    ax.legend(fontsize=_LGFS)
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)

    # Right: cross-modal loss
    ax = axes[1]
    ax.plot(ep, history["train_cross"], color="#2a9d8f", lw=2, label="Train cross-modal")
    ax.plot(ep, history["val_cross"],   color="#2a9d8f", lw=2, ls="--", label="Val cross-modal")
    ax.set_xlabel("Epoch", fontsize=_LFS)
    ax.set_ylabel("Cosine distance [-]", fontsize=_LFS)
    ax.set_title("Cross-modal alignment loss (paired samples)", fontsize=_TFS)
    ax.legend(fontsize=_LGFS)
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save(fig, out / f"loss_curves{suffix}.png")


def plot_loss_directions(history: dict, out: Path) -> None:
    """Forward (joint→emb) vs backward (emb→joint) reconstruction per modality."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ep = range(1, len(history["train_voice_fwd"]) + 1)

    configs = [
        (axes[0, 0], "voice", "train", "#e63946"),
        (axes[0, 1], "voice", "val",   "#e63946"),
        (axes[1, 0], "traj",  "train", "#457b9d"),
        (axes[1, 1], "traj",  "val",   "#457b9d"),
    ]

    for ax, modality, split, color in configs:
        fwd_key = f"{split}_{modality}_fwd"
        bwd_key = f"{split}_{modality}_bwd"
        ax.plot(ep, history[fwd_key], color=color, lw=2, label="Forward (joint → emb)")
        ax.plot(ep, history[bwd_key], color=color, lw=2, ls="--", label="Backward (emb → joint)")
        ax.set_xlabel("Epoch", fontsize=_LFS - 1)
        ax.set_ylabel("MSE [-]", fontsize=_LFS - 1)
        ax.set_title(f"{modality.capitalize()} — {split}", fontsize=_TFS - 2)
        ax.legend(fontsize=_LGFS - 1)
        ax.tick_params(labelsize=_TKS - 1)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Forward vs Backward reconstruction", fontsize=_TFS)
    fig.tight_layout()
    _save(fig, out / "loss_directions.png")


def plot_lr(history: dict, out: Path) -> None:
    if not history.get("lr"):
        return
    fig, ax = plt.subplots(figsize=(9, 2.5))
    ep = range(1, len(history["lr"]) + 1)
    ax.plot(ep, history["lr"], "m-", lw=2)
    ax.set_xlabel("Epoch", fontsize=_LFS)
    ax.set_ylabel("Learning rate [-]", fontsize=_LFS)
    ax.set_title("Learning rate schedule", fontsize=_TFS)
    ax.set_yscale("log")
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)
    _save(fig, out / "learning_rate.png")


@torch.no_grad()
def plot_joint_alignment(
    voice_realnvp: DirectionalRealNVP,
    traj_realnvp: DirectionalRealNVP,
    voice_embs_real: np.ndarray,
    traj_embs_real: np.ndarray,
    out: Path,
    device: torch.device,
    n_samples: int = 2000,
) -> None:
    """
    For paired real samples, compute cosine similarity between voice and traj
    as projected by their respective RealNVPs into the joint space.
    Also plot the distribution of norms of joint projections.
    """
    voice_realnvp.eval(); traj_realnvp.eval()
    n = min(n_samples, len(voice_embs_real))
    idx = np.random.choice(len(voice_embs_real), n, replace=False)

    v = torch.from_numpy(voice_embs_real[idx]).to(device)
    t = torch.from_numpy(traj_embs_real[idx]).to(device)

    v_joint = voice_realnvp.emb_to_joint(v)   # voice (1280) → joint (2048)
    t_joint = traj_realnvp.emb_to_joint(t)    # traj  (1792) → joint (2048)

    v_norm = F.normalize(v_joint, p=2, dim=1)
    t_norm = F.normalize(t_joint, p=2, dim=1)
    cos_sim = (v_norm * t_norm).sum(dim=1).cpu().numpy()

    v_joint_np = v_joint.cpu().numpy()
    t_joint_np = t_joint.cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Cosine similarity distribution
    ax = axes[0]
    ax.hist(cos_sim, bins=60, color="#2a9d8f", edgecolor="none", alpha=0.8)
    ax.axvline(cos_sim.mean(), color="navy", ls="--", lw=2,
               label=f"mean = {cos_sim.mean():.3f}")
    ax.set_xlabel("Cosine similarity [-]", fontsize=_LFS)
    ax.set_ylabel("Count [-]", fontsize=_LFS)
    ax.set_title("Voice vs Traj cosine similarity in joint space", fontsize=_TFS)
    ax.legend(fontsize=_LGFS)
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)

    # Norm distribution of joint projections
    ax = axes[1]
    v_norms = np.linalg.norm(v_joint_np, axis=1)
    t_norms = np.linalg.norm(t_joint_np, axis=1)
    bins = np.linspace(
        min(v_norms.min(), t_norms.min()), max(v_norms.max(), t_norms.max()), 60
    ).tolist()
    ax.hist(v_norms, bins=bins, alpha=0.6, color="#e63946", label="Voice joint norms")
    ax.hist(t_norms, bins=bins, alpha=0.6, color="#457b9d", label="Traj  joint norms")
    ax.set_xlabel("L2 norm [-]", fontsize=_LFS)
    ax.set_ylabel("Count [-]", fontsize=_LFS)
    ax.set_title("Norm of joint embeddings from RealNVP", fontsize=_TFS)
    ax.legend(fontsize=_LGFS)
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save(fig, out / "joint_alignment.png")


@torch.no_grad()
def plot_reconstruction_scatter(
    voice_realnvp: DirectionalRealNVP,
    traj_realnvp: DirectionalRealNVP,
    voice_embs_real: np.ndarray,
    voice_joints_real: np.ndarray,
    traj_embs_real: np.ndarray,
    traj_joints_real: np.ndarray,
    out: Path,
    device: torch.device,
    n_samples: int = 2000,
) -> None:
    """
    PCA-2D scatter plot comparing true joint embeddings vs RealNVP predictions.
    Shows how well each RealNVP reproduces the FFNN mapping.
    """
    voice_realnvp.eval(); traj_realnvp.eval()
    n = min(n_samples, len(voice_embs_real))
    idx = np.random.choice(len(voice_embs_real), n, replace=False)

    # --- Voice: emb → joint ---
    v_emb = torch.from_numpy(voice_embs_real[idx]).to(device)
    v_joint_pred = voice_realnvp.emb_to_joint(v_emb)   # (n, JOINT_DIM)
    v_joint_true = voice_joints_real[idx]
    v_joint_pred_np = v_joint_pred.cpu().numpy()

    # --- Traj: emb → joint ---
    t_emb = torch.from_numpy(traj_embs_real[idx]).to(device)
    t_joint_pred = traj_realnvp.emb_to_joint(t_emb)    # (n, JOINT_DIM)
    t_joint_true = traj_joints_real[idx]
    t_joint_pred_np = t_joint_pred.cpu().numpy()

    # Fit PCA on all joint embeddings combined (true + predicted for both modalities)
    all_joints = np.concatenate(
        [v_joint_true, v_joint_pred_np, t_joint_true, t_joint_pred_np], axis=0
    )
    pca = PCA(n_components=2)
    pca.fit(all_joints)

    def proj(arr: np.ndarray) -> np.ndarray:
        return pca.transform(arr)

    vt_2d  = proj(v_joint_true)
    vp_2d  = proj(v_joint_pred_np)
    tt_2d  = proj(t_joint_true)
    tp_2d  = proj(t_joint_pred_np)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (true_2d, pred_2d, label) in zip(axes, [
        (vt_2d, vp_2d, "Voice"),
        (tt_2d, tp_2d, "Traj"),
    ]):
        color_true = "#e63946" if label == "Voice" else "#457b9d"
        color_pred = "#ff9f9f" if label == "Voice" else "#a8c5e0"
        ax.scatter(true_2d[:, 0], true_2d[:, 1], s=6, alpha=0.5,
                   c=color_true, label="True joint (FFNN)")
        ax.scatter(pred_2d[:, 0], pred_2d[:, 1], s=6, alpha=0.5,
                   c=color_pred, label="Predicted joint (RealNVP)")
        ax.set_xlabel("PC-1 [-]", fontsize=_LFS)
        ax.set_ylabel("PC-2 [-]", fontsize=_LFS)
        ax.set_title(f"{label} — True vs Predicted joint space (PCA-2D)", fontsize=_TFS)
        ax.legend(markerscale=2, fontsize=_LGFS)
        ax.tick_params(labelsize=_TKS)
        ax.grid(True, alpha=0.3)

    pct = pca.explained_variance_ratio_.cumsum()[1] * 100
    fig.suptitle(f"PCA-2D (cumulative variance: {pct:.1f}%)", fontsize=_TFS)
    fig.tight_layout()
    _save(fig, out / "reconstruction_scatter.png")


# ---------------------------------------------------------------------------
# One-epoch helpers
# ---------------------------------------------------------------------------

def _iter_loaders(
    voice_loader: DataLoader,
    traj_loader: DataLoader,
    paired_loader: DataLoader,
) -> zip:
    """
    Zip the three loaders.  If a loader is shorter, cycle it so that all
    batches from the longest loader are used in every epoch.
    """
    def _cycle(loader: DataLoader):
        while True:
            yield from loader

    n = max(len(voice_loader), len(traj_loader), len(paired_loader))

    def _finite(loader: DataLoader, total: int):
        gen = _cycle(loader)
        for _ in range(total):
            yield next(gen)

    return zip(
        _finite(voice_loader, n),
        _finite(traj_loader,  n),
        _finite(paired_loader, n),
    )


def train_one_epoch(
    voice_realnvp: DirectionalRealNVP,
    traj_realnvp:  DirectionalRealNVP,
    voice_criterion: BijectiveReconstructionLoss,
    traj_criterion:  BijectiveReconstructionLoss,
    optimizer: torch.optim.Optimizer,
    voice_loader: DataLoader,
    traj_loader:  DataLoader,
    paired_loader: DataLoader,
    device: torch.device,
    grad_clip: float,
    lambda_cross: float,
    use_cross: bool,
) -> dict[str, float]:
    voice_realnvp.train(); traj_realnvp.train()
    totals: dict[str, float] = {
        "total": 0., "voice": 0., "traj": 0., "cross": 0.,
        "voice_fwd": 0., "voice_bwd": 0., "traj_fwd": 0., "traj_bwd": 0.,
    }
    n_steps = max(len(voice_loader), len(traj_loader), len(paired_loader))

    for v_batch, t_batch, p_batch in tqdm(
        _iter_loaders(voice_loader, traj_loader, paired_loader),
        total=n_steps, desc="  train", leave=False,
    ):
        v_emb,  v_joint  = v_batch[0].to(device), v_batch[1].to(device)
        t_emb,  t_joint  = t_batch[0].to(device), t_batch[1].to(device)
        vp_emb, tp_emb   = p_batch[0].to(device), p_batch[2].to(device)

        # Bijective reconstruction — voice
        # realnvp(a=joint, b=voice_emb) → (b_pred=voice_pred, a_pred=joint_pred, log_det)
        v_emb_pred, v_joint_pred, _ = voice_realnvp(v_joint, v_emb)
        loss_voice = voice_criterion(v_emb_pred, v_joint_pred, v_emb, v_joint)
        loss_v_fwd = F.mse_loss(v_emb_pred,   v_emb)    # fwd : joint → voice
        loss_v_bwd = F.mse_loss(v_joint_pred, v_joint)  # bwd : voice → joint

        # Bijective reconstruction — traj
        t_emb_pred, t_joint_pred, _ = traj_realnvp(t_joint, t_emb)
        loss_traj = traj_criterion(t_emb_pred, t_joint_pred, t_emb, t_joint)
        loss_t_fwd = F.mse_loss(t_emb_pred,   t_emb)
        loss_t_bwd = F.mse_loss(t_joint_pred, t_joint)

        # Cross-modal alignment on paired real samples (cosine distance, avoids curse of dimensionality)
        loss_cross = torch.tensor(0.0, device=device)
        if use_cross and lambda_cross > 0.0:
            vp_in_joint = voice_realnvp.emb_to_joint(vp_emb)
            tp_in_joint = traj_realnvp.emb_to_joint(tp_emb)
            loss_cross = (1.0 - F.cosine_similarity(vp_in_joint, tp_in_joint, dim=1)).mean()

        loss = loss_voice + loss_traj + lambda_cross * loss_cross

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(voice_realnvp.parameters()) + list(traj_realnvp.parameters()),
            grad_clip,
        )
        optimizer.step()

        totals["total"]     += loss.item()
        totals["voice"]     += loss_voice.item()
        totals["traj"]      += loss_traj.item()
        totals["cross"]     += loss_cross.item()
        totals["voice_fwd"] += loss_v_fwd.item()
        totals["voice_bwd"] += loss_v_bwd.item()
        totals["traj_fwd"]  += loss_t_fwd.item()
        totals["traj_bwd"]  += loss_t_bwd.item()

    return {k: v / n_steps for k, v in totals.items()}


@torch.no_grad()
def validate_one_epoch(
    voice_realnvp: DirectionalRealNVP,
    traj_realnvp:  DirectionalRealNVP,
    voice_criterion: BijectiveReconstructionLoss,
    traj_criterion:  BijectiveReconstructionLoss,
    voice_loader: DataLoader,
    traj_loader:  DataLoader,
    paired_loader: DataLoader,
    device: torch.device,
    lambda_cross: float,
    use_cross: bool,
) -> dict[str, float]:
    voice_realnvp.eval(); traj_realnvp.eval()
    totals: dict[str, float] = {
        "total": 0., "voice": 0., "traj": 0., "cross": 0.,
        "voice_fwd": 0., "voice_bwd": 0., "traj_fwd": 0., "traj_bwd": 0.,
    }
    n_steps = max(len(voice_loader), len(traj_loader), len(paired_loader))

    for v_batch, t_batch, p_batch in _iter_loaders(voice_loader, traj_loader, paired_loader):
        v_emb,  v_joint  = v_batch[0].to(device), v_batch[1].to(device)
        t_emb,  t_joint  = t_batch[0].to(device), t_batch[1].to(device)
        vp_emb, tp_emb   = p_batch[0].to(device), p_batch[2].to(device)

        v_emb_pred, v_joint_pred, _ = voice_realnvp(v_joint, v_emb)
        loss_voice = voice_criterion(v_emb_pred, v_joint_pred, v_emb, v_joint)
        loss_v_fwd = F.mse_loss(v_emb_pred,   v_emb)
        loss_v_bwd = F.mse_loss(v_joint_pred, v_joint)

        t_emb_pred, t_joint_pred, _ = traj_realnvp(t_joint, t_emb)
        loss_traj = traj_criterion(t_emb_pred, t_joint_pred, t_emb, t_joint)
        loss_t_fwd = F.mse_loss(t_emb_pred,   t_emb)
        loss_t_bwd = F.mse_loss(t_joint_pred, t_joint)

        loss_cross = torch.tensor(0.0, device=device)
        if use_cross and lambda_cross > 0.0:
            vp_in_joint = voice_realnvp.emb_to_joint(vp_emb)
            tp_in_joint = traj_realnvp.emb_to_joint(tp_emb)
            loss_cross = (1.0 - F.cosine_similarity(vp_in_joint, tp_in_joint, dim=1)).mean()

        totals["total"]     += (loss_voice + loss_traj + lambda_cross * loss_cross).item()
        totals["voice"]     += loss_voice.item()
        totals["traj"]      += loss_traj.item()
        totals["cross"]     += loss_cross.item()
        totals["voice_fwd"] += loss_v_fwd.item()
        totals["voice_bwd"] += loss_v_bwd.item()
        totals["traj_fwd"]  += loss_t_fwd.item()
        totals["traj_bwd"]  += loss_t_bwd.item()

    return {k: v / n_steps for k, v in totals.items()}


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _save_checkpoint(
    path: Path,
    epoch: int,
    voice_realnvp: DirectionalRealNVP,
    traj_realnvp:  DirectionalRealNVP,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: ReduceLROnPlateau,
    early_stopper: EarlyStopping,
    history: dict,
    best_val: float,
) -> None:
    torch.save(
        {
            "epoch":           epoch,
            "voice_realnvp":   voice_realnvp.state_dict(),
            "traj_realnvp":    traj_realnvp.state_dict(),
            "optimizer":       optimizer.state_dict(),
            "lr_scheduler":    lr_scheduler.scheduler.state_dict(),
            "early_stopper":   {"best_loss": early_stopper.best_loss,
                                "counter":   early_stopper.counter},
            "history":         history,
            "best_val":        best_val,
        },
        path,
    )


def _load_checkpoint(
    path: Path,
    voice_realnvp: DirectionalRealNVP,
    traj_realnvp:  DirectionalRealNVP,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: ReduceLROnPlateau,
    early_stopper: EarlyStopping,
    device: torch.device,
) -> tuple[int, dict, float]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    voice_realnvp.load_state_dict(ckpt["voice_realnvp"])
    traj_realnvp.load_state_dict(ckpt["traj_realnvp"])
    optimizer.load_state_dict(ckpt["optimizer"])
    lr_scheduler.scheduler.load_state_dict(ckpt["lr_scheduler"])
    es = ckpt["early_stopper"]
    early_stopper.best_loss = es["best_loss"]
    early_stopper.counter   = es["counter"]
    print(f"  Resumed from epoch {ckpt['epoch']}  (best val={ckpt['best_val']:.4f})")
    return ckpt["epoch"] + 1, ckpt["history"], ckpt["best_val"]


# ---------------------------------------------------------------------------
# Figure-only helpers
# ---------------------------------------------------------------------------

_CSV_KEYS = [
    "train_total", "val_total",
    "train_voice", "val_voice",
    "train_traj",  "val_traj",
    "train_cross", "val_cross",
    "train_voice_fwd", "val_voice_fwd",
    "train_voice_bwd", "val_voice_bwd",
    "train_traj_fwd",  "val_traj_fwd",
    "train_traj_bwd",  "val_traj_bwd",
    "lr",
]


def _read_csv_history(csv_path: Path) -> dict[str, list]:
    history: dict[str, list] = {k: [] for k in _CSV_KEYS}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in _CSV_KEYS:
                history[k].append(float(row[k]))
    return history


def _load_weights_only(
    path: Path,
    voice_realnvp: DirectionalRealNVP,
    traj_realnvp: DirectionalRealNVP,
    device: torch.device,
) -> int:
    """Load model weights only (no optimizer/scheduler). Returns saved epoch."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    voice_realnvp.load_state_dict(ckpt["voice_realnvp"])
    traj_realnvp.load_state_dict(ckpt["traj_realnvp"])
    epoch = ckpt.get("epoch", 0)
    best_val = ckpt.get("best_val", ckpt.get("val_loss", float("nan")))
    print(f"  Loaded weights from epoch {epoch}  (best val={best_val:.4f})")
    return epoch


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(cfg: type[BijectiveConfig] = BijectiveConfig, figure_only: bool = False) -> None:
    seed_everything(cfg.SEED)
    device = select_torch_device("cuda")
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    progress_dir = cfg.RESULTS_DIR / "progress"
    progress_dir.mkdir(exist_ok=True)

    # ---- Figure-only mode: load weights + CSV history, skip training ---------
    if figure_only:
        csv_path  = cfg.RESULTS_DIR / "training_log.csv"
        last_ckpt = cfg.CHECKPOINT_DIR / "last.pt"
        best_ckpt = cfg.CHECKPOINT_DIR / "best.pt"
        ckpt_path = last_ckpt if last_ckpt.exists() else best_ckpt
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"No checkpoint found in {cfg.CHECKPOINT_DIR} — run training first."
            )
        if not csv_path.exists():
            raise FileNotFoundError(
                f"No training_log.csv found in {cfg.RESULTS_DIR} — run training first."
            )

        print(f"figure_only=True — loading weights from {ckpt_path.name} ...")
        voice_realnvp = DirectionalRealNVP(
            joint_dim=cfg.JOINT_DIM, emb_dim=cfg.VOICE_DIM,
            n_blocks=cfg.N_BLOCKS, hidden_dims=cfg.HIDDEN_DIMS,
            use_actnorm=cfg.USE_ACTNORM, use_tanh=cfg.USE_TANH,
            scale_factor=cfg.SCALE_FACTOR, shift_factor=cfg.SHIFT_FACTOR,
        ).to(device)
        traj_realnvp = DirectionalRealNVP(
            joint_dim=cfg.JOINT_DIM, emb_dim=cfg.TRAJ_DIM,
            n_blocks=cfg.N_BLOCKS, hidden_dims=cfg.HIDDEN_DIMS,
            use_actnorm=cfg.USE_ACTNORM, use_tanh=cfg.USE_TANH,
            scale_factor=cfg.SCALE_FACTOR, shift_factor=cfg.SHIFT_FACTOR,
        ).to(device)
        _load_weights_only(ckpt_path, voice_realnvp, traj_realnvp, device)

        print("Reading training history from CSV ...")
        history = _read_csv_history(csv_path)
        print(f"  {len(history['train_total'])} epochs in log.")

        print("Loading real paired embeddings (no synthetic) ...")
        voice_proj, traj_proj = load_contrastive_projectors(cfg, device)
        voice_real, traj_real = load_real_pairs(cfg)
        voice_joints_real = project_through_ffnn(voice_real, voice_proj, device, cfg.SYNTH_BATCH_SIZE)
        traj_joints_real  = project_through_ffnn(traj_real,  traj_proj,  device, cfg.SYNTH_BATCH_SIZE)

        print("\nSaving figures ...")
        plot_loss_curves(history, cfg.RESULTS_DIR, suffix="_final")
        plot_loss_directions(history, cfg.RESULTS_DIR)
        plot_lr(history, cfg.RESULTS_DIR)
        plot_joint_alignment(
            voice_realnvp, traj_realnvp,
            voice_real, traj_real,
            cfg.RESULTS_DIR, device, n_samples=cfg.N_VIZ_SAMPLES,
        )
        plot_reconstruction_scatter(
            voice_realnvp, traj_realnvp,
            voice_real, voice_joints_real,
            traj_real, traj_joints_real,
            cfg.RESULTS_DIR, device, n_samples=cfg.N_VIZ_SAMPLES,
        )
        print(f"Done. Figures -> {cfg.RESULTS_DIR}")
        return

    # ---- Build dataset -------------------------------------------------------
    print("Building bijective training dataset ...\n")
    voice_embs, voice_joints, traj_embs, traj_joints, n_real = create_bijective_dataset(
        cfg, device=device, seed=cfg.SEED
    )
    print_dataset_stats(voice_embs, voice_joints, traj_embs, traj_joints, n_real)

    # Tensors
    V_emb   = torch.from_numpy(voice_embs)
    V_joint = torch.from_numpy(voice_joints)
    T_emb   = torch.from_numpy(traj_embs)
    T_joint = torch.from_numpy(traj_joints)

    # Voice modality dataset — all samples (real + synthetic)
    voice_ds = TensorDataset(V_emb, V_joint)
    n_v_val  = max(1, int(len(voice_ds) * cfg.VAL_FRACTION))
    n_v_tr   = len(voice_ds) - n_v_val
    voice_tr, voice_val = random_split(
        voice_ds, [n_v_tr, n_v_val],
        generator=torch.Generator().manual_seed(cfg.SEED),
    )

    # Traj modality dataset — all samples
    traj_ds  = TensorDataset(T_emb, T_joint)
    n_t_val  = max(1, int(len(traj_ds) * cfg.VAL_FRACTION))
    n_t_tr   = len(traj_ds) - n_t_val
    traj_tr, traj_val = random_split(
        traj_ds, [n_t_tr, n_t_val],
        generator=torch.Generator().manual_seed(cfg.SEED),
    )

    # Paired dataset — only real samples (for cross-modal alignment)
    paired_ds = TensorDataset(
        V_emb[:n_real], V_joint[:n_real],
        T_emb[:n_real], T_joint[:n_real],
    )
    n_p_val  = max(1, int(n_real * cfg.VAL_FRACTION))
    n_p_tr   = n_real - n_p_val
    paired_tr, paired_val = random_split(
        paired_ds, [n_p_tr, n_p_val],
        generator=torch.Generator().manual_seed(cfg.SEED),
    )

    bs = cfg.BATCH_SIZE
    kw = dict(num_workers=0, pin_memory=True)
    voice_tr_ldr  = DataLoader(voice_tr,  batch_size=bs, shuffle=True,  **kw)
    voice_val_ldr = DataLoader(voice_val, batch_size=bs, shuffle=False, **kw)
    traj_tr_ldr   = DataLoader(traj_tr,   batch_size=bs, shuffle=True,  **kw)
    traj_val_ldr  = DataLoader(traj_val,  batch_size=bs, shuffle=False, **kw)
    pair_tr_ldr   = DataLoader(paired_tr, batch_size=max(1, bs // 2), shuffle=True,  **kw)
    pair_val_ldr  = DataLoader(paired_val, batch_size=max(1, bs // 2), shuffle=False, **kw)

    print(f"Train  — voice: {n_v_tr:,}  traj: {n_t_tr:,}  paired: {n_p_tr:,}")
    print(f"Val    — voice: {n_v_val:,}  traj: {n_t_val:,}  paired: {n_p_val:,}\n")

    # ---- Models --------------------------------------------------------------
    # DirectionalRealNVP automatically sets dim_a = max(joint, emb) so that
    # zero-padding is always on the output side, regardless of which is larger.
    voice_realnvp = DirectionalRealNVP(
        joint_dim=cfg.JOINT_DIM, emb_dim=cfg.VOICE_DIM,
        n_blocks=cfg.N_BLOCKS, hidden_dims=cfg.HIDDEN_DIMS,
        use_actnorm=cfg.USE_ACTNORM, use_tanh=cfg.USE_TANH,
        scale_factor=cfg.SCALE_FACTOR, shift_factor=cfg.SHIFT_FACTOR,
    ).to(device)

    traj_realnvp = DirectionalRealNVP(
        joint_dim=cfg.JOINT_DIM, emb_dim=cfg.TRAJ_DIM,
        n_blocks=cfg.N_BLOCKS, hidden_dims=cfg.HIDDEN_DIMS,
        use_actnorm=cfg.USE_ACTNORM, use_tanh=cfg.USE_TANH,
        scale_factor=cfg.SCALE_FACTOR, shift_factor=cfg.SHIFT_FACTOR,
    ).to(device)

    voice_criterion = BijectiveReconstructionLoss(
        dim_a=cfg.JOINT_DIM, dim_b=cfg.VOICE_DIM,
        lambda_forward=cfg.LAMBDA_FORWARD, lambda_backward=cfg.LAMBDA_BACKWARD,
    )
    traj_criterion = BijectiveReconstructionLoss(
        dim_a=cfg.JOINT_DIM, dim_b=cfg.TRAJ_DIM,
        lambda_forward=cfg.LAMBDA_FORWARD, lambda_backward=cfg.LAMBDA_BACKWARD,
    )

    n_voice_params = sum(p.numel() for p in voice_realnvp.parameters())
    n_traj_params  = sum(p.numel() for p in traj_realnvp.parameters())
    print(f"voice_realnvp: {n_voice_params:,} params  "
          f"(joint={cfg.JOINT_DIM} <-> voice={cfg.VOICE_DIM}, "
          f"joint_is_a={voice_realnvp.joint_is_a}, "
          f"model_dim={voice_realnvp.model_dim}, "
          f"pad_emb={voice_realnvp.pad_emb}, pad_joint={voice_realnvp.pad_joint})")
    print(f"traj_realnvp:  {n_traj_params:,} params  "
          f"(joint={cfg.JOINT_DIM} <-> traj={cfg.TRAJ_DIM}, "
          f"joint_is_a={traj_realnvp.joint_is_a}, "
          f"model_dim={traj_realnvp.model_dim}, "
          f"pad_emb={traj_realnvp.pad_emb}, pad_joint={traj_realnvp.pad_joint})\n")

    # ---- Optimiser / callbacks -----------------------------------------------
    all_params = list(voice_realnvp.parameters()) + list(traj_realnvp.parameters())
    optimizer     = torch.optim.AdamW(all_params, lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    early_stopper = EarlyStopping(min_delta=1e-4, patience=cfg.EARLY_STOPPING_PATIENCE)
    lr_scheduler  = ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.LR_FACTOR,
        patience=cfg.LR_PATIENCE, min_lr=cfg.LR_MIN,
    )

    # ---- Resume if last.pt exists -------------------------------------------
    last_ckpt = cfg.CHECKPOINT_DIR / "last.pt"
    start_epoch: int
    history: dict[str, list]
    best_val: float

    history_keys = [
        "train_total", "val_total",
        "train_voice", "val_voice",
        "train_traj",  "val_traj",
        "train_cross", "val_cross",
        "train_voice_fwd", "val_voice_fwd",
        "train_voice_bwd", "val_voice_bwd",
        "train_traj_fwd",  "val_traj_fwd",
        "train_traj_bwd",  "val_traj_bwd",
        "lr",
    ]
    csv_columns = ["epoch"] + history_keys

    if last_ckpt.exists():
        print(f"Checkpoint found — resuming from {last_ckpt} ...")
        start_epoch, history, best_val = _load_checkpoint(
            last_ckpt, voice_realnvp, traj_realnvp,
            optimizer, lr_scheduler, early_stopper, device,
        )
        csv_logger = CSVLogger(
            str(cfg.RESULTS_DIR / "training_log.csv"), columns=csv_columns, mode="a"
        )
    else:
        start_epoch = 1
        best_val    = float("inf")
        history     = {k: [] for k in history_keys}
        csv_logger  = CSVLogger(
            str(cfg.RESULTS_DIR / "training_log.csv"), columns=csv_columns
        )

    # ---- Training loop -------------------------------------------------------
    header = (f"{'Epoch':<7} | {'Total':>8} | {'Voice':>8} | {'Traj':>8} | "
              f"{'Cross':>8} | {'Val':>8} | {'LR':>10}")
    print(header)
    print("-" * len(header))

    for epoch in range(start_epoch, cfg.EPOCHS + 1):
        tr = train_one_epoch(
            voice_realnvp, traj_realnvp,
            voice_criterion, traj_criterion,
            optimizer,
            voice_tr_ldr, traj_tr_ldr, pair_tr_ldr,
            device, cfg.GRAD_CLIP, cfg.LAMBDA_CROSS, cfg.USE_CROSS_MODAL_LOSS,
        )
        val = validate_one_epoch(
            voice_realnvp, traj_realnvp,
            voice_criterion, traj_criterion,
            voice_val_ldr, traj_val_ldr, pair_val_ldr,
            device, cfg.LAMBDA_CROSS, cfg.USE_CROSS_MODAL_LOSS,
        )

        lr = optimizer.param_groups[0]["lr"]

        for key in ["total", "voice", "traj", "cross",
                    "voice_fwd", "voice_bwd", "traj_fwd", "traj_bwd"]:
            history[f"train_{key}"].append(tr[key])
            history[f"val_{key}"].append(val[key])
        history["lr"].append(lr)

        csv_logger.log({
            "epoch": epoch,
            "train_total": tr["total"],     "val_total": val["total"],
            "train_voice": tr["voice"],     "val_voice": val["voice"],
            "train_traj":  tr["traj"],      "val_traj":  val["traj"],
            "train_cross": tr["cross"],     "val_cross": val["cross"],
            "train_voice_fwd": tr["voice_fwd"], "val_voice_fwd": val["voice_fwd"],
            "train_voice_bwd": tr["voice_bwd"], "val_voice_bwd": val["voice_bwd"],
            "train_traj_fwd":  tr["traj_fwd"],  "val_traj_fwd":  val["traj_fwd"],
            "train_traj_bwd":  tr["traj_bwd"],  "val_traj_bwd":  val["traj_bwd"],
            "lr": lr,
        })

        print(f"{epoch:<7} | {tr['total']:>8.4f} | {tr['voice']:>8.4f} | "
              f"{tr['traj']:>8.4f} | {tr['cross']:>8.4f} | "
              f"{val['total']:>8.4f} | {lr:>10.2e}")

        # Save best checkpoint
        if val["total"] < best_val:
            best_val = val["total"]
            torch.save(
                {
                    "epoch":         epoch,
                    "voice_realnvp": voice_realnvp.state_dict(),
                    "traj_realnvp":  traj_realnvp.state_dict(),
                    "val_loss":      best_val,
                    "cfg": {
                        "VOICE_DIM": cfg.VOICE_DIM, "TRAJ_DIM": cfg.TRAJ_DIM,
                        "JOINT_DIM": cfg.JOINT_DIM, "N_BLOCKS":  cfg.N_BLOCKS,
                        "HIDDEN_DIMS": cfg.HIDDEN_DIMS,
                    },
                },
                cfg.CHECKPOINT_DIR / "best.pt",
            )

        _save_checkpoint(
            cfg.CHECKPOINT_DIR / "last.pt",
            epoch, voice_realnvp, traj_realnvp,
            optimizer, lr_scheduler, early_stopper, history, best_val,
        )

        if epoch % cfg.PLOT_EVERY == 0:
            plot_loss_curves(history, progress_dir, suffix=f"_epoch_{epoch:04d}")

        lr_scheduler.step(val["total"])

        if early_stopper.check_stop(val["total"], voice_realnvp):
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    # ---- Final figures -------------------------------------------------------
    print("\nSaving final figures ...")
    voice_embs_real = voice_embs[:n_real]
    traj_embs_real  = traj_embs[:n_real]
    voice_joints_real = voice_joints[:n_real]
    traj_joints_real  = traj_joints[:n_real]

    plot_loss_curves(history, cfg.RESULTS_DIR, suffix="_final")
    plot_loss_directions(history, cfg.RESULTS_DIR)
    plot_lr(history, cfg.RESULTS_DIR)
    plot_joint_alignment(
        voice_realnvp, traj_realnvp,
        voice_embs_real, traj_embs_real,
        cfg.RESULTS_DIR, device, n_samples=cfg.N_VIZ_SAMPLES,
    )
    plot_reconstruction_scatter(
        voice_realnvp, traj_realnvp,
        voice_embs_real, voice_joints_real,
        traj_embs_real, traj_joints_real,
        cfg.RESULTS_DIR, device, n_samples=cfg.N_VIZ_SAMPLES,
    )

    csv_logger.close()
    print(f"\nDone. Best val loss: {best_val:.4f}")
    print(f"Figures      -> {cfg.RESULTS_DIR}")
    print(f"Checkpoints  -> {cfg.CHECKPOINT_DIR}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure-only", action="store_true",
                        help="Skip training; regenerate figures from saved checkpoint + CSV.")
    args = parser.parse_args()
    train(BijectiveConfig, figure_only=args.figure_only)
