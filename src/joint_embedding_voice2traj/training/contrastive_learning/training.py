"""
training.py — Contrastive learning (InfoNCE) for joint voice-trajectory embedding.

Pipeline
--------
1. Load pre-computed voice embeddings  (N, VOICE_DIM)   from H5 files.
2. Load pre-computed traj  embeddings  (N, 14, 128)      from .npy files.
3. Align pairs by sample_index, flatten traj -> (N, 1792).
4. Train two FFNN projectors into a shared JOINT_DIM space with InfoNCE loss.
5. Save checkpoints + training figures to RESULTS_DIR.

Figures saved
-------------
- loss_curves.png          : train / val InfoNCE loss
- loss_directions.png      : voice->traj and traj->voice losses separately
- temperature.png          : learnable tau over epochs
- recall_at_k.png          : Recall@1/5/10 on validation set
- cosine_similarity.png    : positive vs negative cosine sim distributions (final)
- learning_rate.png        : LR schedule
"""

from __future__ import annotations

from pathlib import Path

import h5py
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
from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN, InfoNCELoss
from joint_embedding_voice2traj.training.contrastive_learning.config_contrastive import (
    ContrastiveConfig,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_tower(
    tower: str,
    voice_dir: Path,
    traj_dir: Path,
    voice_model: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Returns aligned (voice_embs, traj_embs) for one tower, or None if no pairs.

    voice_embs : (N_paired, VOICE_DIM)
    traj_embs  : (N_paired, TRAJ_SEQ_LEN, TRAJ_D_MODEL)
    """
    voice_path    = voice_dir / f"{tower}_embeddings_{voice_model}_meanpooled.h5"
    traj_emb_path = traj_dir / tower / "embeddings.npy"
    traj_meta_path = traj_dir / tower / "metadata.npz"

    if not voice_path.exists() or not traj_emb_path.exists():
        print(f"  [SKIP] {tower}: missing files")
        return None

    with h5py.File(voice_path, "r") as f:
        v_ds: h5py.Dataset = f["embeddings"]      # type: ignore[assignment]
        i_ds: h5py.Dataset = f["sample_indices"]  # type: ignore[assignment]
        voice_embs   = np.array(v_ds[:], dtype=np.float32)
        voice_indices = np.array(i_ds[:])

    traj_embs_all = np.load(traj_emb_path)                   # (N, 14, 128)
    traj_meta     = np.load(traj_meta_path, allow_pickle=True)
    traj_indices  = traj_meta["sample_indices"]

    # Build lookup: sample_index -> row in traj_embs_all
    traj_index_to_row: dict[int, int] = {
        int(idx): row
        for row, idx in enumerate(traj_indices)
        if int(idx) != -1
    }

    paired_voice, paired_traj = [], []
    for v_row, s_idx in enumerate(voice_indices):
        t_row = traj_index_to_row.get(int(s_idx))
        if t_row is not None:
            paired_voice.append(voice_embs[v_row])
            paired_traj.append(traj_embs_all[t_row])

    if not paired_voice:
        return None

    return (
        np.array(paired_voice, dtype=np.float32),
        np.array(paired_traj,  dtype=np.float32),
    )


def load_all_pairs(cfg: type[ContrastiveConfig]) -> tuple[np.ndarray, np.ndarray]:
    """
    Load and concatenate paired embeddings across all towers.

    Returns:
        voice_all : (N_total, VOICE_DIM)
        traj_all  : (N_total, TRAJ_SEQ_LEN * TRAJ_D_MODEL)   flattened
    """
    voice_list, traj_list = [], []
    for tower in cfg.TOWERS:
        result = _load_tower(tower, cfg.VOICE_EMBEDDING_DIR, cfg.TRAJ_EMBEDDING_DIR, cfg.VOICE_MODEL)
        if result is None:
            continue
        v, t = result
        voice_list.append(v)
        traj_list.append(t.reshape(len(t), -1))   # (N, 14*128)
        print(f"  {tower}: {len(v):,} pairs")

    voice_all = np.concatenate(voice_list, axis=0)
    traj_all  = np.concatenate(traj_list,  axis=0)
    print(f"\n  Total: {len(voice_all):,} paired samples  "
          f"| voice={voice_all.shape[1]}D  traj={traj_all.shape[1]}D\n")
    return voice_all, traj_all


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def recall_at_k(
    voice_proj: nn.Module,
    traj_proj:  nn.Module,
    loader:     DataLoader,
    ks:         list[int],
    device:     torch.device,
) -> dict[str, float]:
    """
    For each voice in the validation set, rank all trajectories by cosine similarity
    in the joint space. Recall@K = fraction of samples where the true pair is ranked
    in the top K.
    """
    voice_proj.eval(); traj_proj.eval()

    all_v, all_t = [], []
    for v_batch, t_batch in loader:
        all_v.append(voice_proj(v_batch.to(device)))
        all_t.append(traj_proj(t_batch.to(device)))

    V = torch.nn.functional.normalize(torch.cat(all_v), p=2, dim=1)
    T = torch.nn.functional.normalize(torch.cat(all_t), p=2, dim=1)

    sim    = torch.matmul(V, T.T)   # (N, N)
    N      = sim.size(0)
    labels = torch.arange(N, device=device)

    results = {}
    for k in ks:
        top_k = sim.topk(min(k, N), dim=1).indices
        hits  = (top_k == labels.unsqueeze(1)).any(dim=1)
        results[f"R@{k}"] = hits.float().mean().item()
    return results


@torch.no_grad()
def cosine_sim_distribution(
    voice_proj: nn.Module,
    traj_proj:  nn.Module,
    loader:     DataLoader,
    device:     torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (positive_sims, negative_sims) from the first batch."""
    voice_proj.eval(); traj_proj.eval()
    v_batch, t_batch = next(iter(loader))
    V = torch.nn.functional.normalize(voice_proj(v_batch.to(device)), p=2, dim=1)
    T = torch.nn.functional.normalize(traj_proj(t_batch.to(device)),  p=2, dim=1)
    sim = torch.matmul(V, T.T).cpu().numpy()
    N       = sim.shape[0]
    pos_sim = sim[np.arange(N), np.arange(N)]
    neg_sim = sim[~np.eye(N, dtype=bool)]
    return pos_sim, neg_sim


# ---------------------------------------------------------------------------
# One-epoch train / validate
# ---------------------------------------------------------------------------

def train_one_epoch(
    voice_proj: nn.Module,
    traj_proj:  nn.Module,
    criterion:  InfoNCELoss,
    optimizer:  torch.optim.Optimizer,
    loader:     DataLoader,
    device:     torch.device,
    grad_clip:  float,
) -> tuple[float, float, float]:
    voice_proj.train(); traj_proj.train()
    total_loss = total_v2t = total_t2v = 0.0
    all_params = (list(voice_proj.parameters())
                  + list(traj_proj.parameters())
                  + list(criterion.parameters()))

    for v_batch, t_batch in tqdm(loader, desc="  train", leave=False):
        v_emb = voice_proj(v_batch.to(device))
        t_emb = traj_proj(t_batch.to(device))
        loss, lv2t, lt2v = criterion(v_emb, t_emb)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
        optimizer.step()

        total_loss += loss.item()
        total_v2t  += lv2t.item()
        total_t2v  += lt2v.item()

    n = len(loader)
    return total_loss / n, total_v2t / n, total_t2v / n


@torch.no_grad()
def validate_one_epoch(
    voice_proj: nn.Module,
    traj_proj:  nn.Module,
    criterion:  InfoNCELoss,
    loader:     DataLoader,
    device:     torch.device,
) -> tuple[float, float, float]:
    voice_proj.eval(); traj_proj.eval()
    total_loss = total_v2t = total_t2v = 0.0

    for v_batch, t_batch in loader:
        v_emb = voice_proj(v_batch.to(device))
        t_emb = traj_proj(t_batch.to(device))
        loss, lv2t, lt2v = criterion(v_emb, t_emb)
        total_loss += loss.item()
        total_v2t  += lv2t.item()
        total_t2v  += lt2v.item()

    n = len(loader)
    return total_loss / n, total_v2t / n, total_t2v / n


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

# Consistent font sizes for paper / presentation use
_TFS  = 16   # title
_LFS  = 14   # axis labels
_LGFS = 12   # legend
_TKS  = 12   # tick labels


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curves(history: dict, out: Path, suffix: str = "") -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ep = range(1, len(history["train_loss"]) + 1)
    ax.plot(ep, history["train_loss"], "b-",  lw=2, label="Train")
    ax.plot(ep, history["val_loss"],   "r--", lw=2, label="Val")
    ax.set_xlabel("Epoch", fontsize=_LFS)
    ax.set_ylabel("InfoNCE loss [-]", fontsize=_LFS)
    ax.set_title("Symmetric InfoNCE — Train / Val", fontsize=_TFS)
    ax.legend(fontsize=_LGFS)
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)
    _save(fig, out / f"loss_curves{suffix}.png")


def plot_loss_directions(history: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ep = range(1, len(history["train_v2t"]) + 1)
    for ax, split in zip(axes, ["train", "val"]):
        ax.plot(ep, history[f"{split}_v2t"], lw=2, label="Voice→Traj")
        ax.plot(ep, history[f"{split}_t2v"], lw=2, label="Traj→Voice")
        ax.set_xlabel("Epoch", fontsize=_LFS)
        ax.set_ylabel("Cross-entropy [-]", fontsize=_LFS)
        ax.set_title(f"{split.capitalize()} — per-direction losses", fontsize=_TFS)
        ax.legend(fontsize=_LGFS)
        ax.tick_params(labelsize=_TKS)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, out / "loss_directions.png")


def plot_temperature(history: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ep = range(1, len(history["temperature"]) + 1)
    ax.plot(ep, history["temperature"], "g-", lw=2)
    ax.set_xlabel("Epoch", fontsize=_LFS)
    ax.set_ylabel(r"$\mathrm{\tau}$ [-]", fontsize=_LFS)
    ax.set_title(r"Learned InfoNCE temperature $\mathrm{\tau}$", fontsize=_TFS)
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)
    _save(fig, out / "temperature.png")


def plot_recall(history: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ep = range(1, len(history["R@1"]) + 1)
    colors = {"R@1": "#e63946", "R@5": "#457b9d", "R@10": "#2a9d8f"}
    for key, color in colors.items():
        if key in history:
            ax.plot(ep, history[key], color=color, lw=2, label=key)
    ax.set_xlabel("Epoch", fontsize=_LFS)
    ax.set_ylabel("Recall [-]", fontsize=_LFS)
    ax.set_title("Recall@K (validation)", fontsize=_TFS)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=_LGFS)
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)
    _save(fig, out / "recall_at_k.png")


def plot_cosine_distributions(pos: np.ndarray, neg: np.ndarray, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    bins: list[float] = np.linspace(-1, 1, 80).tolist()
    ax.hist(neg, bins=bins, alpha=0.5, color="steelblue", label="Negatives", density=True)
    ax.hist(pos, bins=bins, alpha=0.7, color="tomato",    label="Positives", density=True)
    ax.axvline(neg.mean(), color="steelblue", ls="--", lw=1.5, label=f"Neg mean {neg.mean():.3f}")
    ax.axvline(pos.mean(), color="tomato",    ls="--", lw=1.5, label=f"Pos mean {pos.mean():.3f}")
    ax.set_xlabel("Cosine similarity [-]", fontsize=_LFS)
    ax.set_ylabel("Density [-]", fontsize=_LFS)
    ax.set_title("Positive vs Negative cosine similarities (joint space)", fontsize=_TFS)
    ax.legend(fontsize=_LGFS)
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)
    _save(fig, out / "cosine_similarity.png")


def plot_lr(history: dict, out: Path) -> None:
    if not history.get("lr"):
        return
    fig, ax = plt.subplots(figsize=(9, 2.5))
    ep = range(1, len(history["lr"]) + 1)
    ax.plot(ep, history["lr"], "m-", lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch", fontsize=_LFS)
    ax.set_ylabel("Learning rate [-]", fontsize=_LFS)
    ax.set_title("Learning rate schedule", fontsize=_TFS)
    ax.tick_params(labelsize=_TKS)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, out / "learning_rate.png")


def plot_loss_and_lr(history: dict, out: Path, suffix: str = "") -> None:
    """Combined figure: InfoNCE loss (top) + learning rate schedule (bottom), shared x-axis."""
    if not history.get("lr"):
        return
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9, 6.5), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    fig.subplots_adjust(hspace=0.08)

    ep = range(1, len(history["train_loss"]) + 1)

    ax_top.plot(ep, history["train_loss"], "b-",  lw=2, label="Train")
    ax_top.plot(ep, history["val_loss"],   "r--", lw=2, label="Val")
    ax_top.set_ylabel("InfoNCE loss [-]", fontsize=_LFS)
    ax_top.set_title("InfoNCE loss and learning rate", fontsize=_TFS)
    ax_top.legend(fontsize=_LGFS)
    ax_top.tick_params(labelsize=_TKS, labelbottom=False)
    ax_top.grid(True, alpha=0.3)

    ax_bot.plot(ep, history["lr"], "m-", lw=2)
    ax_bot.set_yscale("log")
    ax_bot.set_xlabel("Epoch", fontsize=_LFS)
    ax_bot.set_ylabel("Learning rate [-]", fontsize=_LFS)
    ax_bot.tick_params(labelsize=_TKS)
    ax_bot.grid(True, alpha=0.3)

    _save(fig, out / f"loss_and_lr{suffix}.png")


def create_loss_gif(progress_dir: Path, out_path: Path, fps: int = 6) -> None:
    """Animate all periodic loss_and_lr PNG snapshots into a GIF."""
    try:
        from PIL import Image
    except ImportError:
        print("  [GIF] Pillow not installed — skipping GIF creation.")
        return

    frames_paths = sorted(progress_dir.glob("epoch_*/loss_and_lr.png"))
    if len(frames_paths) < 2:
        print("  [GIF] Not enough frames to create GIF.")
        return

    frames = [Image.open(p).convert("RGB") for p in frames_paths]
    duration_ms = int(1000 / fps)
    durations = [duration_ms] * (len(frames) - 1) + [5000]  # Last frame stays 5 seconds
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )
    print(f"  [GIF] {len(frames)} frames @ {fps} fps -> {out_path}")


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _save_checkpoint(
    path: Path,
    epoch: int,
    voice_proj: nn.Module,
    traj_proj: nn.Module,
    criterion: InfoNCELoss,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: ReduceLROnPlateau,
    early_stopper: EarlyStopping,
    history: dict,
    best_val: float,
) -> None:
    torch.save(
        {
            "epoch":         epoch,
            "voice_proj":    voice_proj.state_dict(),
            "traj_proj":     traj_proj.state_dict(),
            "criterion":     criterion.state_dict(),
            "optimizer":     optimizer.state_dict(),
            "lr_scheduler":  lr_scheduler.scheduler.state_dict(),
            "early_stopper": {
                "best_loss": early_stopper.best_loss,
                "counter":   early_stopper.counter,
            },
            "history":   history,
            "best_val":  best_val,
        },
        path,
    )


def _load_checkpoint(
    path: Path,
    voice_proj: nn.Module,
    traj_proj: nn.Module,
    criterion: InfoNCELoss,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: ReduceLROnPlateau,
    early_stopper: EarlyStopping,
    device: torch.device,
) -> tuple[int, dict, float]:
    """Load last.pt and restore all states. Returns (start_epoch, history, best_val)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    voice_proj.load_state_dict(ckpt["voice_proj"])
    traj_proj.load_state_dict(ckpt["traj_proj"])
    criterion.load_state_dict(ckpt["criterion"])
    optimizer.load_state_dict(ckpt["optimizer"])
    lr_scheduler.scheduler.load_state_dict(ckpt["lr_scheduler"])
    es = ckpt["early_stopper"]
    early_stopper.best_loss = es["best_loss"]
    early_stopper.counter   = es["counter"]
    history  = ckpt["history"]
    best_val = ckpt["best_val"]
    start_epoch = ckpt["epoch"] + 1
    print(f"  Resumed from epoch {ckpt['epoch']}  (best val={best_val:.4f})")
    return start_epoch, history, best_val


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train(cfg: type[ContrastiveConfig] = ContrastiveConfig) -> None:
    seed_everything(cfg.SEED)
    device = select_torch_device("cuda")
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    progress_dir = cfg.RESULTS_DIR / "progress"
    progress_dir.mkdir(exist_ok=True)

    # --- Data ---
    print("Loading paired embeddings ...")
    voice_all, traj_all = load_all_pairs(cfg)

    dataset = TensorDataset(
        torch.from_numpy(voice_all),
        torch.from_numpy(traj_all),
    )
    n_val   = int(len(dataset) * cfg.VAL_FRACTION)
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.SEED),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    print(f"Train: {n_train:,}  |  Val: {n_val:,}\n")

    # --- Models ---
    voice_proj = FFNN(
        input_dim=cfg.VOICE_DIM, output_dim=cfg.JOINT_DIM,
        hidden_dims=[cfg.HIDDEN_DIM], dropout=cfg.DROPOUT,
    ).to(device)
    traj_proj = FFNN(
        input_dim=cfg.TRAJ_DIM,  output_dim=cfg.JOINT_DIM,
        hidden_dims=[cfg.HIDDEN_DIM], dropout=cfg.DROPOUT,
    ).to(device)
    criterion = InfoNCELoss(temperature=cfg.TEMPERATURE_INIT, learnable=True).to(device)

    print(f"Voice projector: {sum(p.numel() for p in voice_proj.parameters()):,} params")
    print(f"Traj  projector: {sum(p.numel() for p in traj_proj.parameters()):,} params\n")

    # --- Optimiser / callbacks ---
    all_params = (list(voice_proj.parameters())
                  + list(traj_proj.parameters())
                  + list(criterion.parameters()))
    optimizer     = torch.optim.AdamW(all_params, lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    early_stopper = EarlyStopping(min_delta=1e-4, patience=cfg.EARLY_STOPPING_PATIENCE)
    lr_scheduler  = ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.LR_FACTOR,
        patience=cfg.LR_PATIENCE, min_lr=cfg.LR_MIN,
    )

    # --- Resume if last.pt exists ---
    last_ckpt = cfg.CHECKPOINT_DIR / "last.pt"
    history: dict[str, list]
    best_val: float
    start_epoch: int

    if last_ckpt.exists():
        print(f"Checkpoint found at {last_ckpt} — resuming ...")
        start_epoch, history, best_val = _load_checkpoint(
            last_ckpt, voice_proj, traj_proj, criterion,
            optimizer, lr_scheduler, early_stopper, device,
        )
        # Reopen CSV logger in append mode to continue the log
        csv_logger = CSVLogger(
            str(cfg.RESULTS_DIR / "training_log.csv"),
            columns=["epoch", "train_loss", "val_loss", "train_v2t", "val_v2t",
                     "train_t2v", "val_t2v", "temperature", "lr", "R@1", "R@5", "R@10"],
            mode="a",
        )
    else:
        start_epoch = 1
        best_val    = float("inf")
        history = {
            "train_loss": [], "val_loss": [],
            "train_v2t":  [], "val_v2t":  [],
            "train_t2v":  [], "val_t2v":  [],
            "temperature": [], "lr": [],
            "R@1": [], "R@5": [], "R@10": [],
        }
        csv_logger = CSVLogger(
            str(cfg.RESULTS_DIR / "training_log.csv"),
            columns=["epoch", "train_loss", "val_loss", "train_v2t", "val_v2t",
                     "train_t2v", "val_t2v", "temperature", "lr", "R@1", "R@5", "R@10"],
        )

    header = f"{'Epoch':<7} | {'Train':>8} | {'Val':>8} | {'tau':>7} | {'R@1':>7} | {'R@5':>7} | {'R@10':>7}"
    print(header)
    print("-" * len(header))

    for epoch in range(start_epoch, cfg.EPOCHS + 1):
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
            ("train_loss", tr_loss),  ("val_loss", val_loss),
            ("train_v2t",  tr_v2t),   ("val_v2t",  val_v2t),
            ("train_t2v",  tr_t2v),   ("val_t2v",  val_t2v),
            ("temperature", tau),      ("lr",       lr),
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

        # Save best checkpoint (model weights only — compact)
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

        # Save last checkpoint (full state for resume)
        _save_checkpoint(
            cfg.CHECKPOINT_DIR / "last.pt",
            epoch, voice_proj, traj_proj, criterion,
            optimizer, lr_scheduler, early_stopper, history, best_val,
        )

        # Periodic snapshots every PLOT_EVERY epochs (used for GIF + debug)
        if epoch % cfg.PLOT_EVERY == 0:
            ep_dir = progress_dir / f"epoch_{epoch:04d}"
            plot_loss_curves(history, ep_dir)
            plot_loss_and_lr(history, ep_dir)

        lr_scheduler.step(val_loss)

        if early_stopper.check_stop(val_loss, voice_proj):
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    # --- Final figures ---
    print("\nSaving final figures ...")
    plot_loss_curves(history,           cfg.RESULTS_DIR, suffix="_final")
    plot_loss_and_lr(history,           cfg.RESULTS_DIR, suffix="_final")
    plot_loss_directions(history,       cfg.RESULTS_DIR)
    plot_temperature(history,           cfg.RESULTS_DIR)
    plot_recall(history,                cfg.RESULTS_DIR)
    plot_lr(history,                    cfg.RESULTS_DIR)
    pos_sim, neg_sim = cosine_sim_distribution(voice_proj, traj_proj, val_loader, device)
    plot_cosine_distributions(pos_sim, neg_sim, cfg.RESULTS_DIR)
    create_loss_gif(progress_dir, cfg.RESULTS_DIR / "loss_evolution.gif")

    csv_logger.close()
    print(f"Done. Best val loss: {best_val:.4f}")
    print(f"Figures -> {cfg.RESULTS_DIR}")
    print(f"Checkpoints -> {cfg.CHECKPOINT_DIR}")


if __name__ == "__main__":
    train(ContrastiveConfig)
