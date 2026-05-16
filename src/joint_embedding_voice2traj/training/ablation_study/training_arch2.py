"""
training_arch2.py — Ablation Arch 2: single RealNVP direct mapping.

One DirectionalRealNVP maps directly between trajectory space and voice space,
with no contrastive loss and no joint space.

Architecture:
    traj_emb (1792) ↔ voice_emb (1280)
    DirectionalRealNVP(joint_dim=1792, emb_dim=1280)
      joint_to_emb(traj) → predicted voice (1280)
      emb_to_joint(voice) → predicted traj (1792)

Loss:
    L = λ_fwd * MSE(joint_to_emb(traj), voice_true)
      + λ_bwd * MSE(emb_to_joint(voice), traj_true)

Run:
    uv run python -m joint_embedding_voice2traj.training.ablation_study.training_arch2
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from tqdm import tqdm

from joint_embedding_voice2traj.ml_tools.device_selection import select_torch_device
from joint_embedding_voice2traj.ml_tools.random_seeds_setting import seed_everything
from joint_embedding_voice2traj.ml_tools.train_callbacks import (
    CSVLogger,
    EarlyStopping,
    ReduceLROnPlateau,
)
from joint_embedding_voice2traj.model.real_nvp import DirectionalRealNVP
from joint_embedding_voice2traj.training.ablation_study import config_ablation as cfg
from joint_embedding_voice2traj.training.ablation_study.data_loading import load_all_pairs

LAMBDA_FWD = 0.5   # traj → voice
LAMBDA_BWD = 0.5   # voice → traj


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def reconstruction_loss(
    nvp:        DirectionalRealNVP,
    traj_batch: torch.Tensor,    # (B, TRAJ_DIM)
    voice_batch: torch.Tensor,   # (B, VOICE_DIM)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (total, loss_fwd, loss_bwd).

    fwd: traj → voice prediction  (uses joint_to_emb on traj side)
    bwd: voice → traj prediction  (uses emb_to_joint on voice side)
    """
    voice_pred = nvp.joint_to_emb(traj_batch)   # traj→voice
    traj_pred  = nvp.emb_to_joint(voice_batch)  # voice→traj

    loss_fwd = torch.nn.functional.mse_loss(voice_pred, voice_batch)
    loss_bwd = torch.nn.functional.mse_loss(traj_pred,  traj_batch)
    total    = LAMBDA_FWD * loss_fwd + LAMBDA_BWD * loss_bwd
    return total, loss_fwd, loss_bwd


# ---------------------------------------------------------------------------
# Training / validation step
# ---------------------------------------------------------------------------

def train_one_epoch(
    nvp:       DirectionalRealNVP,
    optimizer: torch.optim.Optimizer,
    loader:    DataLoader,
    device:    torch.device,
    grad_clip: float,
) -> tuple[float, float, float]:
    nvp.train()
    total = fwd = bwd = 0.0
    for voice_batch, traj_batch in tqdm(loader, desc="  train", leave=False):
        loss, lf, lb = reconstruction_loss(
            nvp, traj_batch.to(device), voice_batch.to(device),
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nvp.parameters(), grad_clip)
        optimizer.step()
        total += loss.item(); fwd += lf.item(); bwd += lb.item()

    n = len(loader)
    return total / n, fwd / n, bwd / n


@torch.no_grad()
def validate_one_epoch(
    nvp:    DirectionalRealNVP,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, float]:
    nvp.eval()
    total = fwd = bwd = 0.0
    for voice_batch, traj_batch in loader:
        loss, lf, lb = reconstruction_loss(
            nvp, traj_batch.to(device), voice_batch.to(device),
        )
        total += loss.item(); fwd += lf.item(); bwd += lb.item()
    n = len(loader)
    return total / n, fwd / n, bwd / n


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_loss(history: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ep = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(ep, history["train_loss"], "b-",  lw=2, label="Train")
    axes[0].plot(ep, history["val_loss"],   "r--", lw=2, label="Val")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE loss")
    axes[0].set_title("Arch 2 — Single RealNVP — Total loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(ep, history["train_fwd"], lw=2,        label="Train fwd (traj→voice)")
    axes[1].plot(ep, history["val_fwd"],   lw=2, ls="--", label="Val fwd")
    axes[1].plot(ep, history["train_bwd"], lw=2,        label="Train bwd (voice→traj)")
    axes[1].plot(ep, history["val_bwd"],   lw=2, ls="--", label="Val bwd")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("MSE")
    axes[1].set_title("Per-direction reconstruction losses")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out / "loss_curves.png")


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _save_best(path: Path, epoch: int, nvp: DirectionalRealNVP, val_loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":    epoch,
        "realnvp":  nvp.state_dict(),
        "val_loss": val_loss,
        "cfg": {
            "VOICE_DIM":   cfg.VOICE_DIM,
            "TRAJ_DIM":    cfg.TRAJ_DIM,
            "N_BLOCKS":    cfg.ARCH2_N_BLOCKS,
            "HIDDEN_DIMS": cfg.ARCH2_HIDDEN_DIMS,
        },
    }, path)


def _save_last(path, epoch, nvp, optimizer, lr_scheduler, early_stopper, history, best_val):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":         epoch,
        "realnvp":       nvp.state_dict(),
        "optimizer":     optimizer.state_dict(),
        "lr_scheduler":  lr_scheduler.scheduler.state_dict(),
        "early_stopper": {"best_loss": early_stopper.best_loss, "counter": early_stopper.counter},
        "history":       history,
        "best_val":      best_val,
    }, path)


def _load_last(path, nvp, optimizer, lr_scheduler, early_stopper, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    nvp.load_state_dict(ckpt["realnvp"])
    optimizer.load_state_dict(ckpt["optimizer"])
    lr_scheduler.scheduler.load_state_dict(ckpt["lr_scheduler"])
    early_stopper.best_loss = ckpt["early_stopper"]["best_loss"]
    early_stopper.counter   = ckpt["early_stopper"]["counter"]
    print(f"  Resumed from epoch {ckpt['epoch']}  (best val={ckpt['best_val']:.6f})")
    return ckpt["epoch"] + 1, ckpt["history"], ckpt["best_val"]


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train() -> None:
    seed_everything(cfg.SEED)
    device = select_torch_device("cuda")
    cfg.ARCH2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.ARCH2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Data ---
    print("Loading paired embeddings ...")
    voice_all, traj_all = load_all_pairs(
        cfg.TOWERS, cfg.VOICE_EMBEDDING_DIR, cfg.TRAJ_EMBEDDING_DIR, cfg.VOICE_MODEL,
    )

    dataset = TensorDataset(torch.from_numpy(voice_all), torch.from_numpy(traj_all))
    n_val   = int(len(dataset) * cfg.ARCH2_VAL_FRAC)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.SEED),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.ARCH2_BATCH_SIZE,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.ARCH2_BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=True)
    print(f"Train: {n_train:,}  |  Val: {n_val:,}\n")

    # --- Model ---
    # joint_dim = TRAJ_DIM (larger space), emb_dim = VOICE_DIM (smaller)
    # joint_to_emb(traj) → voice prediction
    # emb_to_joint(voice) → traj prediction
    nvp = DirectionalRealNVP(
        joint_dim=cfg.TRAJ_DIM,
        emb_dim=cfg.VOICE_DIM,
        n_blocks=cfg.ARCH2_N_BLOCKS,
        hidden_dims=cfg.ARCH2_HIDDEN_DIMS,
        use_actnorm=cfg.USE_ACTNORM,
        use_tanh=cfg.USE_TANH,
        scale_factor=cfg.SCALE_FACTOR,
        shift_factor=cfg.SHIFT_FACTOR,
    ).to(device)

    print(f"Single RealNVP: {sum(p.numel() for p in nvp.parameters()):,} params\n")

    optimizer     = torch.optim.AdamW(nvp.parameters(), lr=cfg.ARCH2_LR,
                                      weight_decay=cfg.ARCH2_WEIGHT_DECAY)
    early_stopper = EarlyStopping(min_delta=1e-4, patience=cfg.ARCH2_ES_PATIENCE)
    lr_scheduler  = ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.ARCH2_LR_FACTOR,
        patience=cfg.ARCH2_LR_PATIENCE, min_lr=cfg.ARCH2_LR_MIN,
    )

    last_ckpt = cfg.ARCH2_CKPT_DIR / "last.pt"
    if last_ckpt.exists():
        print(f"Resuming from {last_ckpt} ...")
        start_epoch, history, best_val = _load_last(
            last_ckpt, nvp, optimizer, lr_scheduler, early_stopper, device,
        )
        csv_logger = CSVLogger(
            str(cfg.ARCH2_RESULTS_DIR / "training_log.csv"),
            columns=["epoch", "train_loss", "val_loss", "train_fwd", "val_fwd",
                     "train_bwd", "val_bwd", "lr"],
            mode="a",
        )
    else:
        start_epoch = 1
        best_val    = float("inf")
        history = {k: [] for k in [
            "train_loss", "val_loss", "train_fwd", "val_fwd",
            "train_bwd", "val_bwd", "lr",
        ]}
        csv_logger = CSVLogger(
            str(cfg.ARCH2_RESULTS_DIR / "training_log.csv"),
            columns=["epoch", "train_loss", "val_loss", "train_fwd", "val_fwd",
                     "train_bwd", "val_bwd", "lr"],
        )

    header = (f"{'Epoch':<7} | {'Train':>9} | {'Val':>9} | "
              f"{'Fwd(tr)':>9} | {'Bwd(tr)':>9} | {'LR':>9}")
    print(header); print("-" * len(header))

    for epoch in range(start_epoch, cfg.ARCH2_EPOCHS + 1):
        tr_loss, tr_fwd, tr_bwd = train_one_epoch(
            nvp, optimizer, train_loader, device, cfg.ARCH2_GRAD_CLIP,
        )
        val_loss, val_fwd, val_bwd = validate_one_epoch(nvp, val_loader, device)
        lr = optimizer.param_groups[0]["lr"]

        for key, val in [
            ("train_loss", tr_loss), ("val_loss", val_loss),
            ("train_fwd", tr_fwd),   ("val_fwd", val_fwd),
            ("train_bwd", tr_bwd),   ("val_bwd", val_bwd),
            ("lr", lr),
        ]:
            history[key].append(val)

        csv_logger.log({
            "epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
            "train_fwd": tr_fwd, "val_fwd": val_fwd,
            "train_bwd": tr_bwd, "val_bwd": val_bwd, "lr": lr,
        })
        print(f"{epoch:<7} | {tr_loss:>9.6f} | {val_loss:>9.6f} | "
              f"{tr_fwd:>9.6f} | {tr_bwd:>9.6f} | {lr:>9.2e}")

        if val_loss < best_val:
            best_val = val_loss
            _save_best(cfg.ARCH2_CKPT_DIR / "best.pt", epoch, nvp, best_val)
            print(f"  ✓ best model saved (val={best_val:.6f})")

        _save_last(cfg.ARCH2_CKPT_DIR / "last.pt", epoch, nvp,
                   optimizer, lr_scheduler, early_stopper, history, best_val)

        lr_scheduler.step(val_loss)
        if early_stopper.check_stop(val_loss, nvp):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

        if epoch % 25 == 0:
            _plot_loss(history, cfg.ARCH2_RESULTS_DIR)

    _plot_loss(history, cfg.ARCH2_RESULTS_DIR)
    print(f"\nDone. Best val loss: {best_val:.6f}")


if __name__ == "__main__":
    train()
