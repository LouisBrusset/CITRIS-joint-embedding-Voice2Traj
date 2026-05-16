"""
recompile_gif.py — Regenerate the loss_evolution GIF from the full training log.

Reads training_log.csv, generates missing loss_and_lr.png snapshots for every
epoch folder that lacks one, then rebuilds the animated GIF from all frames.

Usage:
    uv run python -m joint_embedding_voice2traj.training.contrastive_learning.recompile_gif
"""
from __future__ import annotations

import csv
from pathlib import Path

from joint_embedding_voice2traj.training.contrastive_learning.config_contrastive import (
    ContrastiveConfig,
)
from joint_embedding_voice2traj.training.contrastive_learning.training import (
    create_loss_gif,
    plot_loss_and_lr,
)


def _read_csv(csv_path: Path) -> dict[str, list]:
    """Return a history dict (same structure as the training loop) from the CSV."""
    history: dict[str, list] = {
        "train_loss": [], "val_loss": [],
        "train_v2t": [],  "val_v2t": [],
        "train_t2v": [],  "val_t2v": [],
        "temperature": [], "lr": [],
        "R@1": [], "R@5": [], "R@10": [],
    }
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            history["train_loss"].append(float(row["train_loss"]))
            history["val_loss"].append(float(row["val_loss"]))
            history["train_v2t"].append(float(row["train_v2t"]))
            history["val_v2t"].append(float(row["val_v2t"]))
            history["train_t2v"].append(float(row["train_t2v"]))
            history["val_t2v"].append(float(row["val_t2v"]))
            history["temperature"].append(float(row["temperature"]))
            history["lr"].append(float(row["lr"]))
            history["R@1"].append(float(row["R@1"]))
            history["R@5"].append(float(row["R@5"]))
            history["R@10"].append(float(row["R@10"]))
    return history


def recompile_gif(
    cfg: type[ContrastiveConfig] = ContrastiveConfig,
    fps: int = 6,
) -> None:
    results_dir  = cfg.RESULTS_DIR
    progress_dir = results_dir / "progress"
    csv_path     = results_dir / "training_log.csv"

    if not csv_path.exists():
        print(f"CSV not found: {csv_path}")
        return

    print(f"Reading {csv_path} ...")
    full_history = _read_csv(csv_path)
    total_epochs = len(full_history["train_loss"])
    print(f"  {total_epochs} epochs in log.")

    # Epoch folders present on disk, sorted
    epoch_dirs = sorted(progress_dir.glob("epoch_*"))
    print(f"  {len(epoch_dirs)} epoch snapshot folders found.")

    generated = 0
    for ep_dir in epoch_dirs:
        target = ep_dir / "loss_and_lr.png"
        if target.exists():
            continue

        # Infer epoch number from folder name (e.g. epoch_0050 → 50)
        try:
            epoch_num = int(ep_dir.name.split("_")[1])
        except (IndexError, ValueError):
            continue

        if epoch_num > total_epochs:
            print(f"  [SKIP] {ep_dir.name}: epoch {epoch_num} > CSV length {total_epochs}")
            continue

        # Slice history up to this epoch
        partial: dict[str, list] = {k: v[:epoch_num] for k, v in full_history.items()}
        plot_loss_and_lr(partial, ep_dir)
        generated += 1

    print(f"  Generated {generated} missing loss_and_lr.png frames.")

    # Rebuild the GIF
    gif_path = results_dir / "loss_evolution.gif"
    print(f"Rebuilding GIF -> {gif_path} ...")
    create_loss_gif(progress_dir, gif_path, fps=fps)
    print("Done.")


if __name__ == "__main__":
    recompile_gif(ContrastiveConfig)
