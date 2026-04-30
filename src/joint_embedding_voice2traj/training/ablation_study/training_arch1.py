"""
training_arch1.py — Ablation Arch 1: RealNVP contrastive alignment.

Replace the FFNN projectors with RealNVP networks trained end-to-end with the
same symmetric InfoNCE loss.

KEY DESIGN DECISION — direction of the flow:
  The forward direction of RealNVP1D (a→b) is numerically stable:
    ActNorm initializes correctly from the first batch.
    Jacobian exp(s) is bounded by tanh clamping.

  The inverse direction (b→a) causes ActNorm to initialize in the wrong sense,
  amplifying activations by std(x) instead of normalizing them. This leads to
  gradient explosion → NaN in log_temp on the very first batch.

  → Arch 1 projects emb → joint via the FORWARD direction (dim_a=emb, dim_b=joint).

Architecture:
  voice_emb (1280) → ForwardRealNVP.emb_to_joint [forward_a_to_b] → joint (2048)
  traj_emb  (1792) → ForwardRealNVP.emb_to_joint [forward_a_to_b] → joint (2048)
  InfoNCE loss on the joint representations.

Retrieval (after training):
  traj_emb → emb_to_joint → joint → voice_nvp.joint_to_emb [forward_b_to_a] → voice

Run:
    uv run python -m joint_embedding_voice2traj.training.ablation_study.training_arch1
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from tqdm import tqdm

from joint_embedding_voice2traj.ml_tools.device_selection import select_torch_device
from joint_embedding_voice2traj.ml_tools.random_seeds_setting import seed_everything
from joint_embedding_voice2traj.ml_tools.train_callbacks import (
    CSVLogger,
    EarlyStopping,
    ReduceLROnPlateau,
)
from joint_embedding_voice2traj.model.ffnn_contrastive import InfoNCELoss
from joint_embedding_voice2traj.model.real_nvp import RealNVP1D
from joint_embedding_voice2traj.training.ablation_study import config_ablation as cfg
from joint_embedding_voice2traj.training.ablation_study.data_loading import load_all_pairs


# ---------------------------------------------------------------------------
# ForwardRealNVP — wraps RealNVP1D with stable emb→joint semantics
# ---------------------------------------------------------------------------

class ForwardRealNVP(nn.Module):
    """
    RealNVP projector where emb_to_joint uses the FORWARD (stable) direction.

    Internally: RealNVP1D(dim_a=emb_dim, dim_b=joint_dim)
      emb_to_joint: forward_a_to_b  [FORWARD — numerically stable]
      joint_to_emb: forward_b_to_a  [INVERSE — used only for inference/retrieval]

    Note on dimensions:
      model_dim = max(emb_dim, joint_dim) = joint_dim (since joint=2048 > emb)
      emb is padded with zeros to model_dim before passing through the flow.
    """

    def __init__(self, emb_dim: int, joint_dim: int, **nvp_kwargs) -> None:
        super().__init__()
        self.emb_dim   = emb_dim
        self.joint_dim = joint_dim
        self.nvp = RealNVP1D(dim_a=emb_dim, dim_b=joint_dim, **nvp_kwargs)

    def emb_to_joint(self, emb: torch.Tensor) -> torch.Tensor:
        """emb (emb_dim) → joint (joint_dim) via FORWARD direction."""
        joint, _ = self.nvp.forward_a_to_b(emb)
        return joint

    def joint_to_emb(self, joint: torch.Tensor) -> torch.Tensor:
        """joint (joint_dim) → emb (emb_dim) via INVERSE direction."""
        return self.nvp.forward_b_to_a(joint)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _nvp_kwargs() -> dict:
    return dict(
        n_blocks=cfg.N_BLOCKS,
        hidden_dims=cfg.HIDDEN_DIMS,
        use_actnorm=cfg.USE_ACTNORM,
        use_tanh=cfg.USE_TANH,
        scale_factor=cfg.SCALE_FACTOR,
        shift_factor=cfg.SHIFT_FACTOR,
    )


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def recall_at_k(
    voice_nvp: ForwardRealNVP,
    traj_nvp:  ForwardRealNVP,
    loader:    DataLoader,
    ks:        list[int],
    device:    torch.device,
) -> dict[str, float]:
    voice_nvp.eval(); traj_nvp.eval()
    all_v, all_t = [], []
    for v_batch, t_batch in loader:
        all_v.append(voice_nvp.emb_to_joint(v_batch.to(device)))
        all_t.append(traj_nvp.emb_to_joint(t_batch.to(device)))

    V = nn.functional.normalize(torch.cat(all_v), p=2, dim=1)
    T = nn.functional.normalize(torch.cat(all_t), p=2, dim=1)
    sim    = torch.matmul(V, T.T)
    N      = sim.size(0)
    labels = torch.arange(N, device=device)

    results = {}
    for k in ks:
        top_k = sim.topk(min(k, N), dim=1).indices
        hits  = (top_k == labels.unsqueeze(1)).any(dim=1)
        results[f"R@{k}"] = hits.float().mean().item()
    return results


# ---------------------------------------------------------------------------
# Training / validation step
# ---------------------------------------------------------------------------

def _step(
    voice_nvp: ForwardRealNVP,
    traj_nvp:  ForwardRealNVP,
    criterion: InfoNCELoss,
    v_batch:   torch.Tensor,
    t_batch:   torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v_joint = voice_nvp.emb_to_joint(v_batch)   # forward_a_to_b — STABLE
    t_joint = traj_nvp.emb_to_joint(t_batch)    # forward_a_to_b — STABLE
    return criterion(v_joint, t_joint)


def train_one_epoch(
    voice_nvp: ForwardRealNVP,
    traj_nvp:  ForwardRealNVP,
    criterion: InfoNCELoss,
    optimizer: torch.optim.Optimizer,
    loader:    DataLoader,
    device:    torch.device,
    grad_clip: float,
) -> tuple[float, float, float]:
    voice_nvp.train(); traj_nvp.train()
    total = v2t = t2v = 0.0
    n_nan = 0
    all_params = (list(voice_nvp.parameters())
                  + list(traj_nvp.parameters())
                  + list(criterion.parameters()))

    for v_batch, t_batch in tqdm(loader, desc="  train", leave=False):
        loss, lv2t, lt2v = _step(
            voice_nvp, traj_nvp, criterion,
            v_batch.to(device), t_batch.to(device),
        )
        if torch.isnan(loss):
            n_nan += 1
            continue
        optimizer.zero_grad()
        loss.backward()
        # Check for NaN gradients before clipping (NaN grads survive clip_grad_norm)
        has_nan_grad = any(
            p.grad is not None and torch.isnan(p.grad).any()
            for p in all_params
        )
        if has_nan_grad:
            optimizer.zero_grad()
            n_nan += 1
            continue
        torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
        optimizer.step()
        total += loss.item(); v2t += lv2t.item(); t2v += lt2v.item()

    n = max(len(loader) - n_nan, 1)
    if n_nan > 0:
        print(f"  Warning: {n_nan}/{len(loader)} NaN batches skipped.")
    return total / n, v2t / n, t2v / n


@torch.no_grad()
def validate_one_epoch(
    voice_nvp: ForwardRealNVP,
    traj_nvp:  ForwardRealNVP,
    criterion: InfoNCELoss,
    loader:    DataLoader,
    device:    torch.device,
) -> tuple[float, float, float]:
    voice_nvp.eval(); traj_nvp.eval()
    total = v2t = t2v = 0.0
    for v_batch, t_batch in loader:
        loss, lv2t, lt2v = _step(
            voice_nvp, traj_nvp, criterion,
            v_batch.to(device), t_batch.to(device),
        )
        if torch.isnan(loss):
            continue
        total += loss.item(); v2t += lv2t.item(); t2v += lt2v.item()
    n = max(len(loader), 1)
    return total / n, v2t / n, t2v / n


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plot_loss(history: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ep = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(ep, history["train_loss"], "b-",  lw=2, label="Train")
    axes[0].plot(ep, history["val_loss"],   "r--", lw=2, label="Val")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("InfoNCE loss")
    axes[0].set_title("Arch 1 — RealNVP Contrastive — Total loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(ep, history["train_v2t"], lw=2, label="Train V→T")
    axes[1].plot(ep, history["val_v2t"],   lw=2, ls="--", label="Val V→T")
    axes[1].plot(ep, history["train_t2v"], lw=2, label="Train T→V")
    axes[1].plot(ep, history["val_t2v"],   lw=2, ls="--", label="Val T→V")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Cross-entropy")
    axes[1].set_title("Per-direction losses")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out / "loss_curves.png")


def _plot_recall(history: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ep = range(1, len(history["R@1"]) + 1)
    for key, color in [("R@1", "#e63946"), ("R@5", "#457b9d"), ("R@10", "#2a9d8f")]:
        if key in history:
            ax.plot(ep, history[key], color=color, lw=2, label=key)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Recall")
    ax.set_title("Recall@K — Arch 1 (validation)")
    ax.set_ylim(0, 1); ax.legend(); ax.grid(True, alpha=0.3)
    _save_fig(fig, out / "recall_at_k.png")


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _save_best(path: Path, epoch: int, voice_nvp, traj_nvp, val_loss: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":         epoch,
        "voice_realnvp": voice_nvp.state_dict(),
        "traj_realnvp":  traj_nvp.state_dict(),
        "val_loss":      val_loss,
        "arch":          "forward_realnvp",   # flag for evaluate.py
        "cfg": {
            "VOICE_DIM":   cfg.VOICE_DIM,
            "TRAJ_DIM":    cfg.TRAJ_DIM,
            "JOINT_DIM":   cfg.JOINT_DIM,
            "N_BLOCKS":    cfg.N_BLOCKS,
            "HIDDEN_DIMS": cfg.HIDDEN_DIMS,
        },
    }, path)


def _save_last(path, epoch, voice_nvp, traj_nvp, criterion,
               optimizer, lr_scheduler, early_stopper, history, best_val) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":         epoch,
        "voice_realnvp": voice_nvp.state_dict(),
        "traj_realnvp":  traj_nvp.state_dict(),
        "criterion":     criterion.state_dict(),
        "optimizer":     optimizer.state_dict(),
        "lr_scheduler":  lr_scheduler.scheduler.state_dict(),
        "early_stopper": {"best_loss": early_stopper.best_loss, "counter": early_stopper.counter},
        "history":       history,
        "best_val":      best_val,
        "arch":          "forward_realnvp",
    }, path)


def _load_last(path, voice_nvp, traj_nvp, criterion, optimizer,
               lr_scheduler, early_stopper, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    voice_nvp.load_state_dict(ckpt["voice_realnvp"])
    traj_nvp.load_state_dict(ckpt["traj_realnvp"])
    criterion.load_state_dict(ckpt["criterion"])
    optimizer.load_state_dict(ckpt["optimizer"])
    lr_scheduler.scheduler.load_state_dict(ckpt["lr_scheduler"])
    early_stopper.best_loss = ckpt["early_stopper"]["best_loss"]
    early_stopper.counter   = ckpt["early_stopper"]["counter"]
    print(f"  Resumed from epoch {ckpt['epoch']}  (best val={ckpt['best_val']:.4f})")
    return ckpt["epoch"] + 1, ckpt["history"], ckpt["best_val"]


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train() -> None:
    seed_everything(cfg.SEED)
    device = select_torch_device("cuda")
    cfg.ARCH1_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cfg.ARCH1_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Data ---
    print("Loading paired embeddings ...")
    voice_all, traj_all = load_all_pairs(
        cfg.TOWERS, cfg.VOICE_EMBEDDING_DIR, cfg.TRAJ_EMBEDDING_DIR, cfg.VOICE_MODEL,
    )

    dataset = TensorDataset(torch.from_numpy(voice_all), torch.from_numpy(traj_all))
    n_val   = int(len(dataset) * cfg.ARCH1_VAL_FRAC)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.SEED),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.ARCH1_BATCH_SIZE,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.ARCH1_BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=True)
    print(f"Train: {n_train:,}  |  Val: {n_val:,}\n")

    # --- Models ---
    # ForwardRealNVP: emb_to_joint uses forward_a_to_b (STABLE direction)
    nvp_kw = _nvp_kwargs()
    voice_nvp = ForwardRealNVP(emb_dim=cfg.VOICE_DIM, joint_dim=cfg.JOINT_DIM, **nvp_kw).to(device)
    traj_nvp  = ForwardRealNVP(emb_dim=cfg.TRAJ_DIM,  joint_dim=cfg.JOINT_DIM, **nvp_kw).to(device)
    criterion = InfoNCELoss(temperature=cfg.ARCH1_TEMPERATURE_INIT, learnable=True).to(device)

    print(f"Voice ForwardRealNVP: {sum(p.numel() for p in voice_nvp.parameters()):,} params")
    print(f"Traj  ForwardRealNVP: {sum(p.numel() for p in traj_nvp.parameters()):,} params\n")

    all_params = (list(voice_nvp.parameters())
                  + list(traj_nvp.parameters())
                  + list(criterion.parameters()))
    optimizer     = torch.optim.AdamW(all_params, lr=cfg.ARCH1_LR,
                                      weight_decay=cfg.ARCH1_WEIGHT_DECAY)
    early_stopper = EarlyStopping(min_delta=1e-4, patience=cfg.ARCH1_ES_PATIENCE)
    lr_scheduler  = ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.ARCH1_LR_FACTOR,
        patience=cfg.ARCH1_LR_PATIENCE, min_lr=cfg.ARCH1_LR_MIN,
    )

    last_ckpt = cfg.ARCH1_CKPT_DIR / "last.pt"
    if last_ckpt.exists():
        print(f"Resuming from {last_ckpt} ...")
        start_epoch, history, best_val = _load_last(
            last_ckpt, voice_nvp, traj_nvp, criterion,
            optimizer, lr_scheduler, early_stopper, device,
        )
        csv_logger = CSVLogger(
            str(cfg.ARCH1_RESULTS_DIR / "training_log.csv"),
            columns=["epoch", "train_loss", "val_loss", "train_v2t", "val_v2t",
                     "train_t2v", "val_t2v", "temperature", "lr", "R@1", "R@5", "R@10"],
            mode="a",
        )
    else:
        start_epoch = 1
        best_val    = float("inf")
        history = {k: [] for k in [
            "train_loss", "val_loss", "train_v2t", "val_v2t",
            "train_t2v", "val_t2v", "temperature", "lr",
            "R@1", "R@5", "R@10",
        ]}
        csv_logger = CSVLogger(
            str(cfg.ARCH1_RESULTS_DIR / "training_log.csv"),
            columns=["epoch", "train_loss", "val_loss", "train_v2t", "val_v2t",
                     "train_t2v", "val_t2v", "temperature", "lr", "R@1", "R@5", "R@10"],
        )

    header = f"{'Epoch':<7} | {'Train':>8} | {'Val':>8} | {'tau':>7} | {'R@1':>7} | {'R@5':>7} | {'R@10':>7}"
    print(header); print("-" * len(header))

    for epoch in range(start_epoch, cfg.ARCH1_EPOCHS + 1):
        tr_loss, tr_v2t, tr_t2v = train_one_epoch(
            voice_nvp, traj_nvp, criterion, optimizer,
            train_loader, device, cfg.ARCH1_GRAD_CLIP,
        )
        val_loss, val_v2t, val_t2v = validate_one_epoch(
            voice_nvp, traj_nvp, criterion, val_loader, device,
        )
        recalls = recall_at_k(voice_nvp, traj_nvp, val_loader, [1, 5, 10], device)
        tau = criterion.temperature.item()
        lr  = optimizer.param_groups[0]["lr"]

        for key, val in [
            ("train_loss", tr_loss), ("val_loss", val_loss),
            ("train_v2t", tr_v2t),  ("val_v2t", val_v2t),
            ("train_t2v", tr_t2v),  ("val_t2v", val_t2v),
            ("temperature", tau),    ("lr", lr),
        ]:
            history[key].append(val)
        for k, v in recalls.items():
            history[k].append(v)

        csv_logger.log({
            "epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
            "train_v2t": tr_v2t, "val_v2t": val_v2t,
            "train_t2v": tr_t2v, "val_t2v": val_t2v,
            "temperature": tau, "lr": lr,
            "R@1": recalls["R@1"], "R@5": recalls["R@5"], "R@10": recalls["R@10"],
        })
        print(f"{epoch:<7} | {tr_loss:>8.4f} | {val_loss:>8.4f} | {tau:>7.4f} | "
              f"{recalls['R@1']:>7.3f} | {recalls['R@5']:>7.3f} | {recalls['R@10']:>7.3f}")

        if val_loss < best_val:
            best_val = val_loss
            _save_best(cfg.ARCH1_CKPT_DIR / "best.pt", epoch, voice_nvp, traj_nvp, best_val)
            print(f"  ✓ best model saved (val={best_val:.4f})")

        _save_last(cfg.ARCH1_CKPT_DIR / "last.pt", epoch, voice_nvp, traj_nvp,
                   criterion, optimizer, lr_scheduler, early_stopper, history, best_val)

        lr_scheduler.step(val_loss)
        if early_stopper.check_stop(val_loss, voice_nvp):
            print(f"Early stopping triggered at epoch {epoch}.")
            break

        if epoch % 25 == 0:
            _plot_loss(history, cfg.ARCH1_RESULTS_DIR)
            _plot_recall(history, cfg.ARCH1_RESULTS_DIR)

    _plot_loss(history, cfg.ARCH1_RESULTS_DIR)
    _plot_recall(history, cfg.ARCH1_RESULTS_DIR)
    print(f"\nDone. Best val loss: {best_val:.4f}")


if __name__ == "__main__":
    train()
