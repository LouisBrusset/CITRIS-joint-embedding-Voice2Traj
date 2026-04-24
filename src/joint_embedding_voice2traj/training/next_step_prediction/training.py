"""
training.py — Train the StepPredictor on pre-computed MAE encoder representations.

The MAE encoder is FROZEN.  Only StepPredictor weights are learned.

Run:
    uv run python -m joint_embedding_voice2traj.training.next_step_prediction.training

What is trained
---------------
Given the MAE encoder output at the 4 masked positions (B, 4, 128),
predict the 4 future delta z-scores (B, 4, 6).
Loss: MSE in delta z-score space (same space the MAE was trained in).

Outputs (RESULTS_DIR / CHECKPOINT_DIR)
---------------------------------------
  checkpoints/next_step/best.pt   — best validation loss
  checkpoints/next_step/last.pt   — last epoch
  results/next_step_prediction/
    training_log.csv
    loss_curve.png
    per_step_mse.png              — MSE at each of the 4 future steps
    per_feature_mse.png           — MSE per trajectory feature
    sample_trajectories.png       — predicted vs ground-truth lat/lon/alt
"""
from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from joint_embedding_voice2traj.training.next_step_prediction.config_next_step import NextStepConfig
from joint_embedding_voice2traj.training.next_step_prediction.dataset import (
    create_dataloaders,
    reconstruct_absolute,
)
from joint_embedding_voice2traj.training.next_step_prediction.model import StepPredictor


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(prefer: str = "cuda") -> torch.device:
    if prefer == "cuda" and torch.cuda.is_available():
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")
    print(f"Device: {dev}")
    return dev


class EarlyStopping:
    def __init__(self, patience: int) -> None:
        self.patience  = patience
        self.counter   = 0
        self.best_loss = float("inf")

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter   = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


# ---------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model:      StepPredictor,
    loader:     torch.utils.data.DataLoader,
    optimizer:  torch.optim.Optimizer,
    device:     torch.device,
    grad_clip:  float,
) -> float:
    model.train()
    total_loss = 0.0
    for enc_reps, target_deltas, *_ in loader:
        enc_reps      = enc_reps.to(device)       # (B, 4, 128)
        target_deltas = target_deltas.to(device)  # (B, 4, 6)

        pred = model(enc_reps)                    # (B, 4, 6)
        loss = F.mse_loss(pred, target_deltas)

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate_one_epoch(
    model:  StepPredictor,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Returns:
        mean_loss       : float  — overall MSE
        per_step_mse    : (4,)   — MSE per future step
        per_feature_mse : (6,)   — MSE averaged over steps, per feature
    """
    model.eval()
    total_loss   = 0.0
    step_sq_err  = np.zeros(model.n_future,   dtype=np.float64)
    feat_sq_err  = np.zeros(model.n_features, dtype=np.float64)
    n_samples    = 0

    for enc_reps, target_deltas, *_ in loader:
        enc_reps      = enc_reps.to(device)
        target_deltas = target_deltas.to(device)

        pred  = model(enc_reps)              # (B, 4, 6)
        loss  = F.mse_loss(pred, target_deltas)
        total_loss += loss.item()

        err    = (pred - target_deltas).cpu().numpy()   # (B, 4, 6)
        sq_err = err ** 2
        step_sq_err  += sq_err.mean(axis=2).sum(axis=0) # sum over batch, mean over features
        feat_sq_err  += sq_err.mean(axis=1).sum(axis=0) # sum over batch, mean over steps
        n_samples    += enc_reps.size(0)

    return (
        total_loss / len(loader),
        step_sq_err / n_samples,
        feat_sq_err / n_samples,
    )


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _save(path: Path, model: StepPredictor, optimizer, scheduler, stopper, epoch, history, best_val) -> None:
    torch.save({
        "epoch":         epoch,
        "model":         model.state_dict(),
        "optimizer":     optimizer.state_dict(),
        "scheduler":     scheduler.state_dict(),
        "early_stopper": {"best_loss": stopper.best_loss, "counter": stopper.counter},
        "history":       history,
        "best_val":      best_val,
        "model_kwargs": {
            "d_model":     model.net[0].in_features // model.n_future,
            "n_future":    model.n_future,
            "n_features":  model.n_features,
        },
    }, path)


def _load(path: Path, model: StepPredictor, optimizer, scheduler, stopper, device) -> tuple[int, dict, float]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    stopper.best_loss = ckpt["early_stopper"]["best_loss"]
    stopper.counter   = ckpt["early_stopper"]["counter"]
    print(f"  Resumed from epoch {ckpt['epoch']}  (best val={ckpt['best_val']:.6f})")
    return ckpt["epoch"] + 1, ckpt["history"], ckpt["best_val"]


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

FEATURE_NAMES = ["lon", "lat", "alt", "vel", "track", "vrate"]


def _plot_loss_curve(history: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="train")
    ax.plot(epochs, history["val_loss"],   label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (delta z-score)")
    ax.set_title("Next-step prediction — loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _plot_per_step_mse(per_step: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    steps = [f"t+{i+1}" for i in range(len(per_step))]
    ax.bar(steps, per_step, color="steelblue")
    ax.set_ylabel("MSE (delta z-score)")
    ax.set_title("MSE per predicted step")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _plot_per_feature_mse(per_feat: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(FEATURE_NAMES[:len(per_feat)], per_feat, color="coral")
    ax.set_ylabel("MSE (delta z-score)")
    ax.set_title("MSE per feature (averaged over 4 future steps)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def _plot_sample_trajectories(
    model:          StepPredictor,
    loader:         torch.utils.data.DataLoader,
    feature_mean:   np.ndarray,
    feature_std:    np.ndarray,
    n_samples:      int,
    out_path:       Path,
    device:         torch.device,
) -> None:
    """Plot predicted vs ground-truth raw lat / lon / alt for a few samples."""
    enc_reps_all, deltas_all, last_z_all, last_raw_all = [], [], [], []
    for batch in loader:
        enc_reps_all.append(batch[0])
        deltas_all.append(batch[1])
        last_z_all.append(batch[2])
        last_raw_all.append(batch[3])
        if sum(len(x) for x in enc_reps_all) >= n_samples:
            break

    enc_reps  = torch.cat(enc_reps_all,  0)[:n_samples].to(device)
    deltas_gt = torch.cat(deltas_all,    0)[:n_samples].numpy()
    last_z    = torch.cat(last_z_all,    0)[:n_samples].numpy()
    last_raw  = torch.cat(last_raw_all,  0)[:n_samples].numpy()

    deltas_pred = model(enc_reps).cpu().numpy()  # (n, 4, 6)

    raw_pred = reconstruct_absolute(deltas_pred, last_z,    feature_mean, feature_std)
    raw_gt   = reconstruct_absolute(deltas_gt,   last_z,    feature_mean, feature_std)

    feat_idx = {"lat": 1, "lon": 0, "alt": 2}
    fig, axes = plt.subplots(3, n_samples, figsize=(4 * n_samples, 9))
    if n_samples == 1:
        axes = axes[:, np.newaxis]

    steps_future = np.arange(1, 5)
    for col in range(n_samples):
        for row, (feat_name, fi) in enumerate(feat_idx.items()):
            ax = axes[row, col]
            # anchor: last visible point
            anchor_pred = last_raw[col, fi]
            anchor_gt   = last_raw[col, fi]
            gt_vals   = np.concatenate([[anchor_gt],   raw_gt[col, :, fi]])
            pred_vals = np.concatenate([[anchor_pred], raw_pred[col, :, fi]])
            steps_all = np.arange(0, 5)  # 0 = last visible, 1-4 = future

            ax.plot(steps_all, gt_vals,   "o-", color="steelblue", label="ground truth")
            ax.plot(steps_all, pred_vals, "s--", color="coral",    label="predicted")
            ax.axvline(0, color="gray", linestyle=":", linewidth=1)
            if row == 0:
                ax.set_title(f"Sample {col+1}")
            if col == 0:
                ax.set_ylabel(feat_name)
            ax.set_xlabel("future step")
            if col == 0 and row == 0:
                ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

    fig.suptitle("Predicted vs ground-truth trajectory (raw values)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(cfg: type[NextStepConfig] = NextStepConfig) -> None:
    seed_everything(cfg.SEED)
    device = select_device("cuda")
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    progress_dir = cfg.RESULTS_DIR / "progress"
    progress_dir.mkdir(exist_ok=True)

    # ---- Dataset -------------------------------------------------------------
    print("Loading next-step prediction dataset ...\n")
    train_loader, val_loader, dataset = create_dataloaders(cfg)
    print(f"Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

    # ---- Model ---------------------------------------------------------------
    model = StepPredictor(
        d_model     = cfg.D_MODEL,
        n_future    = cfg.N_FUTURE,
        n_features  = cfg.N_FEATURES,
        hidden_dims = cfg.HIDDEN_DIMS,
    ).to(device)
    print(f"\nStepPredictor: {model.n_parameters():,} parameters\n")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", patience=cfg.LR_PATIENCE,
        factor=cfg.LR_FACTOR, min_lr=cfg.LR_MIN,
    )
    stopper = EarlyStopping(patience=cfg.EARLY_STOPPING_PATIENCE)

    history: dict[str, list] = {
        "train_loss": [], "val_loss": [], "lr": [],
    }
    best_val   = float("inf")
    start_epoch = 1

    best_ckpt = cfg.CHECKPOINT_DIR / "best.pt"
    last_ckpt = cfg.CHECKPOINT_DIR / "last.pt"
    if last_ckpt.exists():
        print("Resuming from last checkpoint ...")
        start_epoch, history, best_val = _load(last_ckpt, model, optimizer, scheduler, stopper, device)

    # ---- CSV logger ----------------------------------------------------------
    log_path = cfg.RESULTS_DIR / "training_log.csv"
    log_fields = ["epoch", "train_loss", "val_loss", "lr", "elapsed_s"]
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.DictWriter(f, log_fields).writeheader()

    # ---- Loop ----------------------------------------------------------------
    for epoch in range(start_epoch, cfg.EPOCHS + 1):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, device, cfg.GRAD_CLIP)
        val_loss, per_step_mse, per_feat_mse = validate_one_epoch(model, val_loader, device)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:>4}/{cfg.EPOCHS}  "
            f"train={train_loss:.5f}  val={val_loss:.5f}  "
            f"lr={current_lr:.2e}  [{elapsed:.1f}s]"
        )

        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, log_fields).writerow({
                "epoch": epoch, "train_loss": train_loss,
                "val_loss": val_loss, "lr": current_lr,
                "elapsed_s": f"{elapsed:.1f}",
            })

        # Checkpoint
        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
            _save(best_ckpt, model, optimizer, scheduler, stopper, epoch, history, best_val)
            print(f"  -> New best val loss: {best_val:.5f}")
        _save(last_ckpt, model, optimizer, scheduler, stopper, epoch, history, best_val)

        # Intermediate plots
        if epoch % cfg.PLOT_EVERY == 0 or epoch == cfg.EPOCHS:
            _plot_loss_curve(history, progress_dir / f"loss_epoch{epoch:04d}.png")
            _plot_per_step_mse(per_step_mse, progress_dir / f"step_mse_epoch{epoch:04d}.png")

        # Early stopping
        if stopper.step(val_loss):
            print(f"Early stopping at epoch {epoch}.")
            break

    # ---- Final plots ---------------------------------------------------------
    print("\nGenerating final plots ...")
    _plot_loss_curve(history, cfg.RESULTS_DIR / "loss_curve.png")

    # Recompute final val metrics for bar charts and sample plots
    _, per_step_mse, per_feat_mse = validate_one_epoch(model, val_loader, device)
    _plot_per_step_mse(per_step_mse, cfg.RESULTS_DIR / "per_step_mse.png")
    _plot_per_feature_mse(per_feat_mse, cfg.RESULTS_DIR / "per_feature_mse.png")

    _plot_sample_trajectories(
        model, val_loader,
        dataset.feature_mean, dataset.feature_std,
        n_samples=cfg.N_VIZ_SAMPLES,
        out_path=cfg.RESULTS_DIR / "sample_trajectories.png",
        device=device,
    )

    print(f"\nTraining complete. Best val MSE: {best_val:.5f}")
    print(f"  Checkpoints : {cfg.CHECKPOINT_DIR}")
    print(f"  Results     : {cfg.RESULTS_DIR}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train(NextStepConfig)
