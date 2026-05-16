"""
sweep_training.py — Grid search over projector architectures for joint voice-trajectory embedding.

Tests 8 configurations (4 whisper + 4 wav2vec2) with layer sizes interpreted as
(hidden_dim, joint_dim):
    (2048, 1024), (1024, 1024), (1024, 512), (512, 512)

Each projector: input_dim → hidden_dim → joint_dim

Results saved to results/sweep/:
- train_loss_comparison.png      : all 8 train curves, same scale
- val_loss_comparison.png        : all 8 val curves, same scale
- recall_at_1_comparison.png     : R@1 for all 8 models
- val_directions_subplots.png    : 8 subplots, val v2t & t2v per model
- sweep_summary.tex              : LaTeX table (best values in bold)
- <run_id>/training_log.csv      : per-epoch log per run
- <run_id>/checkpoints/best.pt   : best checkpoint per run
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

from joint_embedding_voice2traj.ml_tools.device_selection import select_torch_device
from joint_embedding_voice2traj.ml_tools.random_seeds_setting import seed_everything
from joint_embedding_voice2traj.ml_tools.train_callbacks import (
    CSVLogger,
    EarlyStopping,
    ReduceLROnPlateau,
)
from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN, InfoNCELoss
from joint_embedding_voice2traj.training.contrastive_learning.config_contrastive import (
    ContrastiveConfig,
)
from joint_embedding_voice2traj.training.contrastive_learning.training import (
    load_all_pairs,
    recall_at_k,
    train_one_epoch,
    validate_one_epoch,
)

# ---------------------------------------------------------------------------
# Sweep definition
# ---------------------------------------------------------------------------

SWEEP_DIR = Path("results/sweep")

SWEEP_CONFIGS: list[dict] = [
    {"voice_model": "whisper",  "hidden_dim": 2048, "joint_dim": 1024},
    {"voice_model": "whisper",  "hidden_dim": 1024, "joint_dim": 1024},
    {"voice_model": "whisper",  "hidden_dim": 1024, "joint_dim": 512},
    {"voice_model": "whisper",  "hidden_dim": 512,  "joint_dim": 512},
    {"voice_model": "wav2vec2", "hidden_dim": 2048, "joint_dim": 1024},
    {"voice_model": "wav2vec2", "hidden_dim": 1024, "joint_dim": 1024},
    {"voice_model": "wav2vec2", "hidden_dim": 1024, "joint_dim": 512},
    {"voice_model": "wav2vec2", "hidden_dim": 512,  "joint_dim": 512},
]

# Color per architecture, linestyle per encoder
_ARCH_COLORS = {
    (2048, 1024): "#e63946",
    (1024, 1024): "#457b9d",
    (1024, 512):  "#2a9d8f",
    (512,  512):  "#f4a261",
}
_ENCODER_LINESTYLE = {
    "whisper":  "-",
    "wav2vec2": "--",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_id(params: dict) -> str:
    return f"{params['voice_model']}_{params['hidden_dim']}_{params['joint_dim']}"


def _run_label(params: dict) -> str:
    return f"{params['voice_model']} ({params['hidden_dim']}→{params['joint_dim']})"


def _line_style(params: dict) -> dict:
    arch = (params["hidden_dim"], params["joint_dim"])
    return {
        "color":     _ARCH_COLORS[arch],
        "linestyle": _ENCODER_LINESTYLE[params["voice_model"]],
        "linewidth": 2,
        "label":     _run_label(params),
    }


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_run_config(params: dict, max_epochs: int) -> type:
    """Dynamically build a ContrastiveConfig subclass for one sweep run."""
    voice_model = params["voice_model"]
    run_id      = _run_id(params)

    base_attrs = {
        k: getattr(ContrastiveConfig, k)
        for k in dir(ContrastiveConfig)
        if not k.startswith("__")
    }
    base_attrs.update(
        VOICE_MODEL   = voice_model,
        VOICE_DIM     = 1280 if voice_model == "whisper" else 1024,
        HIDDEN_DIM    = params["hidden_dim"],
        JOINT_DIM     = params["joint_dim"],
        EPOCHS        = max_epochs,
        PLOT_EVERY    = max_epochs + 9999,   # disable intermediate plots
        RESULTS_DIR   = SWEEP_DIR / run_id,
        CHECKPOINT_DIR= Path("checkpoints/contrastive/sweep") / run_id,
    )
    return type(f"Cfg_{run_id}", (), base_attrs)


# ---------------------------------------------------------------------------
# Single-run training
# ---------------------------------------------------------------------------

def train_single_run(
    cfg,
    voice_tensor: torch.Tensor,
    traj_tensor:  torch.Tensor,
    device:       torch.device,
    log_fn=print,
    pin_memory: bool = True,
) -> tuple[dict, dict]:
    """
    Train one projector pair and return (history, final_metrics).

    Pre-loaded tensors are passed in to avoid reloading data between runs.
    No intermediate figures are saved — only the best checkpoint.
    """
    seed_everything(cfg.SEED)
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Split
    dataset = TensorDataset(voice_tensor, traj_tensor)
    n_val   = int(len(dataset) * cfg.VAL_FRACTION)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.SEED),
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,   batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin_memory,
    )

    # Models
    voice_proj = FFNN(
        input_dim=cfg.VOICE_DIM, output_dim=cfg.JOINT_DIM,
        hidden_dims=[cfg.HIDDEN_DIM], dropout=cfg.DROPOUT,
    ).to(device)
    traj_proj = FFNN(
        input_dim=cfg.TRAJ_DIM, output_dim=cfg.JOINT_DIM,
        hidden_dims=[cfg.HIDDEN_DIM], dropout=cfg.DROPOUT,
    ).to(device)
    criterion = InfoNCELoss(temperature=cfg.TEMPERATURE_INIT, learnable=True).to(device)

    n_voice = sum(p.numel() for p in voice_proj.parameters())
    n_traj  = sum(p.numel() for p in traj_proj.parameters())
    log_fn(f"  Voice proj: {n_voice:,} params  |  Traj proj: {n_traj:,} params")
    log_fn(f"  Architecture: {cfg.VOICE_DIM}→{cfg.HIDDEN_DIM}→{cfg.JOINT_DIM} "
           f"(voice) / {cfg.TRAJ_DIM}→{cfg.HIDDEN_DIM}→{cfg.JOINT_DIM} (traj)")

    all_params = (
        list(voice_proj.parameters())
        + list(traj_proj.parameters())
        + list(criterion.parameters())
    )
    optimizer     = torch.optim.AdamW(all_params, lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    early_stopper = EarlyStopping(min_delta=1e-4, patience=cfg.EARLY_STOPPING_PATIENCE)
    lr_scheduler  = ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.LR_FACTOR,
        patience=cfg.LR_PATIENCE, min_lr=cfg.LR_MIN,
    )

    history: dict[str, list] = {
        "train_loss": [], "val_loss": [],
        "train_v2t":  [], "val_v2t":  [],
        "train_t2v":  [], "val_t2v":  [],
        "temperature": [], "lr": [],
        "R@1": [], "R@5": [], "R@10": [],
    }
    best_val = float("inf")

    csv_logger = CSVLogger(
        str(cfg.RESULTS_DIR / "training_log.csv"),
        columns=["epoch", "train_loss", "val_loss", "train_v2t", "val_v2t",
                 "train_t2v", "val_t2v", "temperature", "lr", "R@1", "R@5", "R@10"],
    )

    header = f"  {'Epoch':<7} | {'Train':>8} | {'Val':>8} | {'R@1':>7}"
    log_fn(header)
    log_fn(f"  {'-' * (len(header) - 2)}")

    for epoch in range(1, cfg.EPOCHS + 1):
        tr_loss, tr_v2t, tr_t2v = train_one_epoch(
            voice_proj, traj_proj, criterion, optimizer,
            train_loader, device, cfg.GRAD_CLIP,
        )
        val_loss, val_v2t, val_t2v = validate_one_epoch(
            voice_proj, traj_proj, criterion, val_loader, device,
        )
        recalls = recall_at_k(voice_proj, traj_proj, val_loader, [1, 5, 10], device)
        tau = criterion.temperature.item()
        lr  = optimizer.param_groups[0]["lr"]

        for key, val in [
            ("train_loss", tr_loss), ("val_loss",   val_loss),
            ("train_v2t",  tr_v2t),  ("val_v2t",    val_v2t),
            ("train_t2v",  tr_t2v),  ("val_t2v",    val_t2v),
            ("temperature", tau),    ("lr",          lr),
        ]:
            history[key].append(val)
        for k, v in recalls.items():
            history[k].append(v)

        csv_logger.log({
            "epoch":      epoch,
            "train_loss": tr_loss,   "val_loss":  val_loss,
            "train_v2t":  tr_v2t,    "val_v2t":   val_v2t,
            "train_t2v":  tr_t2v,    "val_t2v":   val_t2v,
            "temperature": tau,      "lr":        lr,
            "R@1": recalls["R@1"],   "R@5":  recalls["R@5"], "R@10": recalls["R@10"],
        })

        log_fn(f"  {epoch:<7} | {tr_loss:>8.4f} | {val_loss:>8.4f} | {recalls['R@1']:>7.3f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "epoch":      epoch,
                    "voice_proj": voice_proj.state_dict(),
                    "traj_proj":  traj_proj.state_dict(),
                    "criterion":  criterion.state_dict(),
                    "val_loss":   val_loss,
                },
                cfg.CHECKPOINT_DIR / "best.pt",
            )

        lr_scheduler.step(val_loss)
        if early_stopper.check_stop(val_loss, voice_proj):
            log_fn(f"  Early stopping at epoch {epoch}.")
            break

    csv_logger.close()

    final_metrics = {
        "best_val_loss": best_val,
        "best_R@1":  max(history["R@1"])  if history["R@1"]  else 0.0,
        "best_R@5":  max(history["R@5"])  if history["R@5"]  else 0.0,
        "best_R@10": max(history["R@10"]) if history["R@10"] else 0.0,
        "final_R@1":  history["R@1"][-1]  if history["R@1"]  else 0.0,
        "final_R@5":  history["R@5"][-1]  if history["R@5"]  else 0.0,
        "final_R@10": history["R@10"][-1] if history["R@10"] else 0.0,
        "epochs_run": len(history["train_loss"]),
    }
    return history, final_metrics


# ---------------------------------------------------------------------------
# Comparison plots
# ---------------------------------------------------------------------------

# Consistent font sizes for paper / presentation use
_TFS  = 16   # title
_LFS  = 14   # axis labels
_LGFS = 12   # legend
_TKS  = 12   # tick labels


def _plot_loss_comparison(
    all_results: dict,
    key: str,
    title: str,
    ylabel: str,
    filename: str,
    out: Path,
) -> None:
    """Generic helper for train/val loss and recall comparison plots."""
    fig, ax = plt.subplots(figsize=(13, 6))
    for data in all_results.values():
        series = data["history"].get(key, [])
        if not series:
            continue
        ep = range(1, len(series) + 1)
        ax.plot(ep, series, **_line_style(data["params"]))
    ax.set_xlabel("Epoch", fontsize=_LFS)
    ax.set_ylabel(ylabel, fontsize=_LFS)
    ax.set_title(title, fontsize=_TFS)
    ax.legend(fontsize=_LGFS, ncol=2, loc="best")
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)
    _save_fig(fig, out / filename)


def plot_train_loss_comparison(all_results: dict, out: Path) -> None:
    _plot_loss_comparison(
        all_results, "train_loss",
        "Train loss — all 8 configurations",
        "InfoNCE loss [-]", "train_loss_comparison.png", out,
    )


def plot_val_loss_comparison(all_results: dict, out: Path) -> None:
    _plot_loss_comparison(
        all_results, "val_loss",
        "Validation loss — all 8 configurations",
        "InfoNCE loss [-]", "val_loss_comparison.png", out,
    )


def plot_recall_at_1_comparison(all_results: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))
    for data in all_results.values():
        series = data["history"].get("R@1", [])
        if not series:
            continue
        ep = range(1, len(series) + 1)
        ax.plot(ep, series, **_line_style(data["params"]))
    ax.set_xlabel("Epoch", fontsize=_LFS)
    ax.set_ylabel("Recall@1 [-]", fontsize=_LFS)
    ax.set_title("Recall@1 (validation) — all 8 configurations", fontsize=_TFS)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=_LGFS, ncol=2, loc="best")
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)
    _save_fig(fig, out / "recall_at_1_comparison.png")


def plot_val_directions_subplots(all_results: dict, out: Path) -> None:
    """8 subplots — one per configuration — each showing val v2t and t2v curves."""
    n = len(all_results)
    ncols = 4
    nrows = (n + ncols - 1) // ncols  # 2 rows for 8 configs

    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 5 * nrows), sharey=True)
    axes_flat = axes.flatten() if n > 1 else [axes]

    for idx, (run_id, data) in enumerate(all_results.items()):
        ax      = axes_flat[idx]
        history = data["history"]
        params  = data["params"]
        ep = range(1, len(history["val_v2t"]) + 1)
        ax.plot(ep, history["val_v2t"], lw=2, color="#e63946", label="Voice→Traj")
        ax.plot(ep, history["val_t2v"], lw=2, color="#457b9d", label="Traj→Voice")
        ax.set_title(_run_label(params), fontsize=_TFS - 2)
        ax.set_xlabel("Epoch", fontsize=_LFS - 1)
        ax.set_ylabel("Cross-entropy [-]", fontsize=_LFS - 1)
        ax.legend(fontsize=_LGFS - 1)
        ax.tick_params(labelsize=_TKS - 1)
        ax.grid(True, alpha=0.3)

    # Hide any unused axes
    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    fig.suptitle("Validation loss per direction — 8 configurations", fontsize=_TFS)
    fig.tight_layout()
    _save_fig(fig, out / "val_directions_subplots.png")


# ---------------------------------------------------------------------------
# LaTeX table
# ---------------------------------------------------------------------------

def generate_latex_table(all_results: dict, out: Path) -> None:
    """Write a LaTeX table with best metrics per run; best value per column in bold."""
    rows = [
        {
            "label":     _run_label(data["params"]),
            "best_val":  data["metrics"]["best_val_loss"],
            "best_R@1":  data["metrics"]["best_R@1"],
            "best_R@5":  data["metrics"]["best_R@5"],
            "best_R@10": data["metrics"]["best_R@10"],
        }
        for data in all_results.values()
    ]

    col_best = {
        "best_val":  min(r["best_val"]  for r in rows),
        "best_R@1":  max(r["best_R@1"]  for r in rows),
        "best_R@5":  max(r["best_R@5"]  for r in rows),
        "best_R@10": max(r["best_R@10"] for r in rows),
    }
    lower_is_better = {"best_val": True, "best_R@1": False, "best_R@5": False, "best_R@10": False}

    def _fmt(v: float, col: str) -> str:
        s = f"{v:.4f}"
        is_best = abs(v - col_best[col]) < 1e-9
        return f"\\textbf{{{s}}}" if is_best else s

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Sweep results — best metrics over training for each projector configuration}",
        r"\label{tab:sweep_results}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Configuration & Best Val Loss $\downarrow$ & Best R@1 $\uparrow$ "
        r"& Best R@5 $\uparrow$ & Best R@10 $\uparrow$ \\",
        r"\midrule",
    ]
    for r in rows:
        label = r["label"].replace("→", r"$\to$")
        lines.append(
            f"{label} & {_fmt(r['best_val'], 'best_val')} "
            f"& {_fmt(r['best_R@1'], 'best_R@1')} "
            f"& {_fmt(r['best_R@5'], 'best_R@5')} "
            f"& {_fmt(r['best_R@10'], 'best_R@10')} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    tex_path = out / "sweep_summary.tex"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  LaTeX table -> {tex_path}")


# ---------------------------------------------------------------------------
# Main sweep entry point
# ---------------------------------------------------------------------------

def run_sweep(max_epochs: int = 10, parallel: bool = False, n_workers: int = 8) -> None:
    """
    Train 8 projector configurations and generate comparison outputs.

    Architecture grid:
        voice encoder  : whisper (1280-D) or wav2vec2 (1024-D)
        (hidden, joint): (2048, 1024) | (1024, 1024) | (1024, 512) | (512, 512)

    Results written to results/sweep/.

    Args:
        max_epochs: Maximum training epochs per run. Default 10 (smoke-test).
                    Set to 250 for a full training sweep.
        parallel:   Run all 8 configurations concurrently via threads. Requires
                    enough GPU VRAM (~1 GB per run, 8 GB total for 8 workers).
        n_workers:  Number of parallel threads (default 8 = one per config).
    """
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    device = select_torch_device("cuda")

    # --- Pre-load embeddings (always done on the main thread) ---
    cached_data: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for params in SWEEP_CONFIGS:
        vm = params["voice_model"]
        if vm not in cached_data:
            cfg_tmp = make_run_config(params, max_epochs)
            print(f"Loading {vm} embeddings ...")
            voice_np, traj_np = load_all_pairs(cfg_tmp)
            cached_data[vm] = (
                torch.from_numpy(voice_np),
                torch.from_numpy(traj_np),
            )

    all_results: dict[str, dict] = {}

    if not parallel:
        # ------------------------------------------------------------------ #
        # Sequential path (original behaviour)                               #
        # ------------------------------------------------------------------ #
        for i, params in enumerate(SWEEP_CONFIGS):
            run_id = _run_id(params)
            label  = _run_label(params)
            print(f"\n{'=' * 64}")
            print(f"[{i + 1}/{len(SWEEP_CONFIGS)}]  {label}")
            print(f"{'=' * 64}")

            cfg = make_run_config(params, max_epochs)
            voice_tensor, traj_tensor = cached_data[params["voice_model"]]

            history, metrics = train_single_run(cfg, voice_tensor, traj_tensor, device)
            all_results[run_id] = {"history": history, "metrics": metrics, "params": params}

            print(f"\n  => Best val loss: {metrics['best_val_loss']:.4f}  "
                  f"Best R@1: {metrics['best_R@1']:.4f}  "
                  f"Epochs: {metrics['epochs_run']}")

    else:
        # ------------------------------------------------------------------ #
        # Parallel path: one thread per config, logs buffered then flushed   #
        # in original order so the output is identical to the sequential run #
        # ------------------------------------------------------------------ #
        # pin_memory=False avoids CUDA pinned-memory contention across threads
        results_map: dict[str, tuple] = {}

        def _train_one(i: int, params: dict):
            run_id = _run_id(params)
            label  = _run_label(params)
            logs: list[str] = []

            logs.append(f"\n{'=' * 64}")
            logs.append(f"[{i + 1}/{len(SWEEP_CONFIGS)}]  {label}")
            logs.append(f"{'=' * 64}")

            cfg = make_run_config(params, max_epochs)
            voice_tensor, traj_tensor = cached_data[params["voice_model"]]

            history, metrics = train_single_run(
                cfg, voice_tensor, traj_tensor, device,
                log_fn=logs.append, pin_memory=False,
            )

            logs.append(
                f"\n  => Best val loss: {metrics['best_val_loss']:.4f}  "
                f"Best R@1: {metrics['best_R@1']:.4f}  "
                f"Epochs: {metrics['epochs_run']}"
            )
            return run_id, history, metrics, params, logs

        print(f"\nLaunching {len(SWEEP_CONFIGS)} runs in parallel "
              f"({n_workers} workers) ...")

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            future_to_idx = {
                executor.submit(_train_one, i, params): i
                for i, params in enumerate(SWEEP_CONFIGS)
            }
            for future in as_completed(future_to_idx):
                run_id, history, metrics, params, logs = future.result()
                results_map[run_id] = (history, metrics, params, logs)

        # Flush logs in original submission order
        for params in SWEEP_CONFIGS:
            run_id = _run_id(params)
            history, metrics, params_out, logs = results_map[run_id]
            for line in logs:
                print(line)
            all_results[run_id] = {
                "history": history, "metrics": metrics, "params": params_out,
            }

    # --- Generate comparison outputs (same for both paths) ---
    print(f"\n{'=' * 64}")
    print(f"Generating comparison figures in {SWEEP_DIR} ...")
    plot_train_loss_comparison(all_results, SWEEP_DIR)
    plot_val_loss_comparison(all_results, SWEEP_DIR)
    plot_recall_at_1_comparison(all_results, SWEEP_DIR)
    plot_val_directions_subplots(all_results, SWEEP_DIR)
    generate_latex_table(all_results, SWEEP_DIR)

    print("\nAll sweep results:")
    print(f"  {'Config':<35} | {'Best Val':>9} | {'Best R@1':>9} | {'Epochs':>7}")
    print(f"  {'-' * 70}")
    for run_id, data in all_results.items():
        m = data["metrics"]
        print(f"  {_run_label(data['params']):<35} | {m['best_val_loss']:>9.4f} "
              f"| {m['best_R@1']:>9.4f} | {m['epochs_run']:>7}")
    print(f"\nDone. Results -> {SWEEP_DIR.resolve()}")


if __name__ == "__main__":
    run_sweep(max_epochs=250, parallel=True)
    # run_sweep(max_epochs=250)           # sequential fallback
    # run_sweep(max_epochs=10)            # smoke-test
