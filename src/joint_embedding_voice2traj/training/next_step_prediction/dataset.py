"""
dataset.py — NextStepDataset for trajectory next-step prediction.

Loads pre-computed MAE encoder outputs (embeddings.npy) and the raw
trajectory features (metadata.npz) produced by retrieve_traj_features.py.

Each sample exposes:
  encoder_reps   : (N_FUTURE, D_MODEL)  — MAE encoder output at masked positions
  target_deltas  : (N_FUTURE, N_FEATURES) — ground-truth delta z-scores (steps 10-13)
  last_visible_z : (N_FEATURES,)        — z-score at step 9 (for cumsum reconstruction)
  last_visible_raw: (N_FEATURES,)       — raw feature at step 9 (for display)

The delta z-score convention (from the MAE):
    z[t]     = (raw[t] - feature_mean) / feature_std
    delta[0] = z[0]
    delta[t] = z[t] - z[t-1]   for t > 0

Reconstruction from predicted deltas starting at step 10:
    z[10] = z[9] + delta_pred[0]
    z[11] = z[10] + delta_pred[1]  ...
    raw[t] = z[t] * feature_std + feature_mean
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_mae_norm_stats(mae_ckpt_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract (feature_mean, feature_std) from the MAE checkpoint.
    These are the per-feature normalisation stats used during encoding.
    """
    import torch as _torch
    ckpt = _torch.load(mae_ckpt_path, map_location="cpu", weights_only=False)
    cfg  = ckpt["config"]
    mean = np.array(cfg["feature_mean"], dtype=np.float32)
    std  = np.array(cfg["feature_std"],  dtype=np.float32)
    return mean, std


def _to_delta_zscores(
    raw: np.ndarray,           # (N, T, F)
    mean: np.ndarray,          # (F,)
    std: np.ndarray,           # (F,)
) -> np.ndarray:               # (N, T, F)
    z = (raw - mean) / std
    d = np.empty_like(z)
    d[:, 0, :]  = z[:, 0, :]
    d[:, 1:, :] = z[:, 1:, :] - z[:, :-1, :]
    return d.astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class NextStepDataset(Dataset):
    """
    Args:
        towers            : list of tower names to include
        traj_embedding_dir: root directory containing <tower>/embeddings.npy
        mae_ckpt_path     : path to the MAE best.pt — used for norm stats only
        n_context         : number of visible timesteps (default 10)
        n_future          : number of predicted timesteps (default 4)
    """

    def __init__(
        self,
        towers:             list[str],
        traj_embedding_dir: Path,
        mae_ckpt_path:      Path,
        n_context:          int = 10,
        n_future:           int = 4,
    ) -> None:
        self.n_context = n_context
        self.n_future  = n_future

        self.feature_mean, self.feature_std = _load_mae_norm_stats(mae_ckpt_path)

        enc_reps_list:       list[np.ndarray] = []
        target_deltas_list:  list[np.ndarray] = []
        last_z_list:         list[np.ndarray] = []
        last_raw_list:       list[np.ndarray] = []
        past_raw_list:       list[np.ndarray] = []

        for tower in towers:
            tower_dir = Path(traj_embedding_dir) / tower
            emb_path  = tower_dir / "embeddings.npy"
            meta_path = tower_dir / "metadata.npz"

            if not emb_path.exists() or not meta_path.exists():
                print(f"  [SKIP] {tower}: missing embeddings or metadata")
                continue

            # (N, 14, 128) — per-timestep MAE encoder output
            embs = np.load(emb_path)
            meta = np.load(meta_path, allow_pickle=True)

            # (N, 14, 6) raw features [lon, lat, alt, vel, track, vrate]
            raw = meta["raw_features"].astype(np.float32)

            # Replace NaNs (missing data) with 0 before normalising
            raw = np.where(np.isnan(raw), 0.0, raw)

            # Delta z-scores (same as MAE encoding pipeline)
            deltas = _to_delta_zscores(raw, self.feature_mean, self.feature_std)

            enc_reps_list.append(embs[:, n_context:, :])        # (N, 4, 128)
            target_deltas_list.append(deltas[:, n_context:, :]) # (N, 4, 6)
            last_z_list.append(
                (raw[:, n_context - 1, :] - self.feature_mean) / self.feature_std
            )                                                    # (N, 6)
            last_raw_list.append(raw[:, n_context - 1, :])      # (N, 6)
            past_raw_list.append(raw[:, :n_context, :])         # (N, 10, 6)

            print(f"  {tower}: {len(embs):,} samples")

        self.encoder_reps    = np.concatenate(enc_reps_list,      axis=0).astype(np.float32)
        self.target_deltas   = np.concatenate(target_deltas_list, axis=0).astype(np.float32)
        self.last_visible_z  = np.concatenate(last_z_list,        axis=0).astype(np.float32)
        self.last_visible_raw= np.concatenate(last_raw_list,      axis=0).astype(np.float32)
        self.past_raw        = np.concatenate(past_raw_list,      axis=0).astype(np.float32)

        print(f"\n  Total samples: {len(self.encoder_reps):,}")
        print(f"  encoder_reps  : {self.encoder_reps.shape}")
        print(f"  target_deltas : {self.target_deltas.shape}\n")

    def __len__(self) -> int:
        return len(self.encoder_reps)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        return (
            torch.from_numpy(self.encoder_reps[idx]),     # (4, 128)
            torch.from_numpy(self.target_deltas[idx]),    # (4, 6)
            torch.from_numpy(self.last_visible_z[idx]),   # (6,)
            torch.from_numpy(self.last_visible_raw[idx]), # (6,)
            torch.from_numpy(self.past_raw[idx]),         # (10, 6)
        )


# ---------------------------------------------------------------------------
# Reconstruction helper  (exported for evaluate.py and training plots)
# ---------------------------------------------------------------------------

def reconstruct_absolute(
    predicted_deltas: np.ndarray,   # (B, N_FUTURE, 6)  delta z-scores
    last_visible_z:   np.ndarray,   # (B, 6)             z-score at step N_CONTEXT-1
    feature_mean:     np.ndarray,   # (6,)
    feature_std:      np.ndarray,   # (6,)
) -> np.ndarray:                    # (B, N_FUTURE, 6)  raw feature values
    """
    Cumsum predicted deltas from the last visible z-score, then denormalise.
    """
    B, H, F = predicted_deltas.shape
    z_pred = np.empty((B, H, F), dtype=np.float32)
    z_prev = last_visible_z  # (B, 6)
    for t in range(H):
        z_pred[:, t, :] = z_prev + predicted_deltas[:, t, :]
        z_prev = z_pred[:, t, :]
    return z_pred * feature_std + feature_mean


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def create_dataloaders(
    cfg,
    towers:             list[str] | None = None,
) -> tuple[DataLoader, DataLoader, NextStepDataset]:
    """
    Returns (train_loader, val_loader, full_dataset).
    The full dataset is returned so callers can access norm stats.
    """
    from joint_embedding_voice2traj.training.next_step_prediction.config_next_step import NextStepConfig
    if towers is None:
        towers = cfg.TOWERS

    dataset = NextStepDataset(
        towers             = towers,
        traj_embedding_dir = cfg.TRAJ_EMBEDDING_DIR,
        mae_ckpt_path      = cfg.MAE_CHECKPOINT,
        n_context          = cfg.N_CONTEXT,
        n_future           = cfg.N_FUTURE,
    )

    n_total = len(dataset)
    n_val   = max(1, int(n_total * cfg.VAL_FRACTION))
    n_train = n_total - n_val

    rng   = np.random.default_rng(cfg.SEED)
    perm  = rng.permutation(n_total)
    train_ds = Subset(dataset, perm[:n_train].tolist())
    val_ds   = Subset(dataset, perm[n_train:].tolist())

    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=1, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=1, pin_memory=True,
    )
    return train_loader, val_loader, dataset
