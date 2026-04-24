"""
retrieve_traj_features.py
--------------------------
Inference: encode trajectories from the joint HDF5 dataset into the trajectory
latent space using the pre-trained transformer MAE (OpenSky checkpoint).

For each 14-step trajectory:
  - Points 0–9  : visible context (10 points)
  - Points 10–13: masked (4 future points hidden from the encoder)

The encoder embeds the sequence with the last 4 positions replaced by mask
tokens, then mean-pools the encoder output to produce a fixed-size embedding.

Source data  : D:/joint_dataset_voice_traj_v2/<tower>/shard_*.h5
Output       : D:/joint_dataset_traj_embedding/<tower>/
                 embeddings.npy     — float32 (N, D_MODEL)
                 metadata.npz       — sample_indices, icao24, callsigns, timestamps
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_VOICE2TRAJ_ROOT = Path(__file__).resolve().parents[4]   # repo root
_MAE_REPO        = _VOICE2TRAJ_ROOT.parent / "CITRIS-modern-transformer-encoding"   # sibling repo with the MAE model implementation - hosted on GitHub: https://github.com/matu1003/CITRIS-modern-transformer-encoding

for _p in [str(_VOICE2TRAJ_ROOT), str(_MAE_REPO)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATASET_DIR    = Path("D:/joint_dataset_voice_traj_v2")
EMBEDDINGS_DIR = Path("D:/joint_dataset_traj_embedding")
CHECKPOINT_PATH = _MAE_REPO / "checkpoints" / "stage1_transformer_opensky_v0" / "best.pt"

BATCH_SIZE  = 256
N_CONTEXT   = 10   # visible timesteps
N_FUTURE    = 4    # masked timesteps
SEQ_LEN     = N_CONTEXT + N_FUTURE  # 14

# HDF5 trajectory columns: [time_position, lon, lat, alt, vel, track, vrate]
TRAJ_FEATURE_COLS = slice(1, 7)   # drop time_position (col 0)
TRAJ_TIME_COL     = 0

# ---------------------------------------------------------------------------
# Import MAE model from sibling repo (added to sys.path above)
# ---------------------------------------------------------------------------

from models.mae.transformer import TrajectoryMAE  # type: ignore[import]  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(ckpt_path: Path, device: torch.device) -> tuple[TrajectoryMAE, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg  = ckpt["config"]
    model = TrajectoryMAE(
        d_model  = cfg["d_model"],
        n_heads  = cfg.get("n_heads", 4),
        n_layers = cfg["n_layers"],
        seq_len  = cfg.get("seq_len", SEQ_LEN),
        dropout  = 0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(device)
    return model, cfg


def _normalise(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def _to_deltas(z: np.ndarray) -> np.ndarray:
    """Absolute z-scores → delta representation: d[0]=z[0], d[t]=z[t]-z[t-1]."""
    d = np.empty_like(z)
    d[:, 0, :] = z[:, 0, :]
    d[:, 1:, :] = z[:, 1:, :] - z[:, :-1, :]
    return d


@torch.no_grad()
def encode_masked(
    model:     TrajectoryMAE,
    values:    torch.Tensor,   # (B, 14, 6)  delta z-scores
    dt:        torch.Tensor,   # (B, 14)     normalised Δt
    n_context: int = N_CONTEXT,
) -> torch.Tensor:
    """
    Encode trajectories with the last (SEQ_LEN - n_context) positions masked.
    Returns per-timestep encoder embeddings: (B, T, D_MODEL).
    The future 4 positions receive the mask token so the encoder has no
    information about them, but their output vectors are preserved for
    downstream prediction.
    """
    B, T, _ = values.shape
    mask = torch.zeros(B, T, dtype=torch.bool, device=values.device)
    mask[:, n_context:] = True  # mask future 4 points

    x = model._encode_inputs(values, mask, dt)
    for layer in model.encoder:
        x = layer(x)
    x = model.encoder_norm(x)   # (B, T, D)
    return x                     # (B, T, D) — all 14 timestep vectors


def process_shard(
    shard_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """
    Load one HDF5 shard.

    Returns:
        raw_features   : (N, 14, 6) float32  — [lon, lat, alt, vel, track, vrate]
        timestamps     : (N, 14)    float64  — Unix seconds (time_position)
        sample_indices : (N,)       int
        icao24         : list[str]  length N
        callsigns      : list[str]  length N
    """
    with h5py.File(shard_path, "r") as f:
        traj_ds:    h5py.Dataset = f["trajectories"]    # type: ignore[assignment]
        idx_ds:     h5py.Dataset = f["sample_indices"]  # type: ignore[assignment]
        meta_ds:    h5py.Dataset = f["metadata_json"]   # type: ignore[assignment]
        traj_full      = traj_ds[:]            # (N, 14, 7)
        sample_indices = idx_ds[:]
        metadata_raw   = meta_ds.asstr()[:]    # variable-length UTF-8 strings

    raw_features = np.array(traj_full[:, :, TRAJ_FEATURE_COLS], dtype=np.float32)
    timestamps   = np.array(traj_full[:, :, TRAJ_TIME_COL],     dtype=np.float64)

    icao24    = []
    callsigns = []
    for m_bytes in metadata_raw:
        if not m_bytes:
            icao24.append("")
            callsigns.append("")
            continue
        m = json.loads(m_bytes)
        icao24.append(m.get("icao24", ""))
        callsigns.append(m.get("callsign", ""))

    return raw_features, timestamps, sample_indices, icao24, callsigns


def extract_embeddings(
    model:        TrajectoryMAE,
    raw_features: np.ndarray,   # (N, 14, 6)
    timestamps:   np.ndarray,   # (N, 14)
    cfg:          dict,
    device:       torch.device,
) -> np.ndarray:
    """
    Normalise → deltas → build dt → run masked encoder in batches.
    Returns (N, T, D_MODEL) float32  — per-timestep encoder output, all 14 steps.
    """
    feature_mean = np.array(cfg["feature_mean"], dtype=np.float32)
    feature_std  = np.array(cfg["feature_std"],  dtype=np.float32)
    dt_mean: float = float(cfg.get("dt_mean", 27.0))
    dt_std:  float = float(cfg.get("dt_std",   8.0))

    features_clean = np.where(np.isnan(raw_features), 0.0, raw_features)
    z      = _normalise(features_clean, feature_mean, feature_std)  # (N, 14, 6)
    deltas = _to_deltas(z)                                           # (N, 14, 6)

    N, T = timestamps.shape
    dt_raw       = np.empty((N, T), dtype=np.float32)
    dt_raw[:, 0] = dt_mean
    dt_raw[:, 1:] = (timestamps[:, 1:] - timestamps[:, :-1]).astype(np.float32)
    dt_norm = ((dt_raw - dt_mean) / dt_std).astype(np.float32)

    all_embeddings: list[np.ndarray] = []

    for start in range(0, N, BATCH_SIZE):
        end    = min(start + BATCH_SIZE, N)
        values = torch.from_numpy(deltas[start:end]).to(device)
        dt     = torch.from_numpy(dt_norm[start:end]).to(device)

        emb = encode_masked(model, values, dt)
        all_embeddings.append(emb.cpu().numpy())

        print(f"  [{end:>7,}/{N:,}]", end="\r")

    print()
    return np.concatenate(all_embeddings, axis=0)   # (N, D_MODEL)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(dataset_dir: Path, output_dir: Path, ckpt_path: Path) -> None:
    device = get_device()
    print(f"Device: {device}")

    print(f"Loading checkpoint: {ckpt_path}")
    model, cfg = load_model(ckpt_path, device)
    print(f"Model loaded — {model.n_parameters():,} parameters, d_model={cfg['d_model']}")

    tower_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    if not tower_dirs:
        raise RuntimeError(f"No tower directories found in {dataset_dir}")

    print(f"\nFound {len(tower_dirs)} tower(s): {[d.name for d in tower_dirs]}\n")

    for tower_dir in tower_dirs:
        shards = sorted(tower_dir.glob("shard_*.h5"))
        if not shards:
            print(f"[SKIP] {tower_dir.name}: no shards found")
            continue

        print(f"-- {tower_dir.name} ({len(shards)} shard(s))")

        all_features:       list[np.ndarray] = []
        all_timestamps:     list[np.ndarray] = []
        all_sample_indices: list[np.ndarray] = []
        all_icao24:         list[str]         = []
        all_callsigns:      list[str]         = []

        for shard_path in shards:
            feats, ts, s_idx, icao, cs = process_shard(shard_path)
            all_features.append(feats)
            all_timestamps.append(ts)
            all_sample_indices.append(s_idx)
            all_icao24.extend(icao)
            all_callsigns.extend(cs)
            print(f"  Loaded {shard_path.name}: {len(feats):,} samples")

        raw_features   = np.concatenate(all_features,        axis=0)
        timestamps     = np.concatenate(all_timestamps,      axis=0)
        sample_indices = np.concatenate(all_sample_indices,  axis=0)

        print(f"  Total: {len(raw_features):,} trajectories — extracting embeddings …")
        embeddings = extract_embeddings(model, raw_features, timestamps, cfg, device)
        print(f"  Embedding shape: {embeddings.shape}")

        tower_out = output_dir / tower_dir.name
        tower_out.mkdir(parents=True, exist_ok=True)

        np.save(tower_out / "embeddings.npy", embeddings)
        np.savez(
            tower_out / "metadata.npz",
            sample_indices = sample_indices,
            icao24         = np.array(all_icao24,    dtype=object),
            callsigns      = np.array(all_callsigns, dtype=object),
            timestamps     = timestamps,
            raw_features   = raw_features,
        )
        print(f"  Saved -> {tower_out}\n")

    print("Done.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run(DATASET_DIR, EMBEDDINGS_DIR, CHECKPOINT_PATH)
