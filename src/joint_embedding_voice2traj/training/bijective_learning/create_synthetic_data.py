"""
create_synthetic_data.py — Build training data for bijective RealNVP learning.

Pipeline
--------
1. Load trained FFNN projectors (voice + traj) from the contrastive checkpoint.
2. Load real paired (voice, traj) embeddings from H5 / npy files.
3. Synthesise new input samples that densely cover the embedding bounding box:
     a. Uniform random points within the per-dimension [min, max] of real data.
     b. Gaussian noise around randomly chosen real samples.
4. Pass every sample (real + synthetic) through the frozen FFNN -> joint space.
5. Return four arrays ready for RealNVP training:

     voice_embs_all  : (N_total_voice, VOICE_DIM)   first n_real rows = real, paired
     voice_joints_all: (N_total_voice, JOINT_DIM)
     traj_embs_all   : (N_total_traj,  TRAJ_DIM)    first n_real rows = real, paired
     traj_joints_all : (N_total_traj,  JOINT_DIM)
     n_real          : int  — number of paired real samples
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import h5py
from pathlib import Path

from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN
from joint_embedding_voice2traj.training.bijective_learning.config_bijective import BijectiveConfig


# ---------------------------------------------------------------------------
# Contrastive projector loading
# ---------------------------------------------------------------------------

def load_contrastive_projectors(
    cfg: type[BijectiveConfig],
    device: torch.device,
) -> tuple[nn.Module, nn.Module]:
    """Return (voice_proj, traj_proj) loaded from the contrastive best.pt, frozen."""
    ckpt = torch.load(cfg.CONTRASTIVE_CHECKPOINT, map_location=device, weights_only=False)

    voice_proj = FFNN(
        input_dim=cfg.VOICE_DIM,
        output_dim=cfg.JOINT_DIM,
        hidden_dims=[cfg.CONTRASTIVE_HIDDEN_DIM],
        dropout=cfg.CONTRASTIVE_DROPOUT,
    ).to(device)
    traj_proj = FFNN(
        input_dim=cfg.TRAJ_DIM,
        output_dim=cfg.JOINT_DIM,
        hidden_dims=[cfg.CONTRASTIVE_HIDDEN_DIM],
        dropout=cfg.CONTRASTIVE_DROPOUT,
    ).to(device)

    voice_proj.load_state_dict(ckpt["voice_proj"])
    traj_proj.load_state_dict(ckpt["traj_proj"])
    voice_proj.eval()
    traj_proj.eval()

    for p in voice_proj.parameters():
        p.requires_grad_(False)
    for p in traj_proj.parameters():
        p.requires_grad_(False)

    return voice_proj, traj_proj


# ---------------------------------------------------------------------------
# Raw embedding loading  (same pairing logic as contrastive training)
# ---------------------------------------------------------------------------

def _load_tower(
    tower: str,
    voice_dir: Path,
    traj_dir: Path,
    voice_model: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    voice_path     = voice_dir / f"{tower}_embeddings_{voice_model}_meanpooled.h5"
    traj_emb_path  = traj_dir / tower / "embeddings.npy"
    traj_meta_path = traj_dir / tower / "metadata.npz"

    if not voice_path.exists() or not traj_emb_path.exists():
        print(f"  [SKIP] {tower}: missing files")
        return None

    with h5py.File(voice_path, "r") as f:
        v_ds: h5py.Dataset = f["embeddings"]       # type: ignore[assignment]
        i_ds: h5py.Dataset = f["sample_indices"]   # type: ignore[assignment]
        voice_embs    = np.array(v_ds[:], dtype=np.float32)
        voice_indices = np.array(i_ds[:], dtype=int)

    traj_embs_all = np.load(traj_emb_path)
    traj_meta     = np.load(traj_meta_path, allow_pickle=True)
    traj_indices  = traj_meta["sample_indices"]

    traj_idx2row: dict[int, int] = {
        int(idx): row for row, idx in enumerate(traj_indices) if int(idx) != -1
    }

    paired_voice, paired_traj = [], []
    for v_row, s_idx in enumerate(voice_indices):
        t_row = traj_idx2row.get(int(s_idx))
        if t_row is not None:
            paired_voice.append(voice_embs[v_row])
            paired_traj.append(traj_embs_all[t_row].flatten())  # (14*128,)

    if not paired_voice:
        return None

    return (
        np.array(paired_voice, dtype=np.float32),
        np.array(paired_traj,  dtype=np.float32),
    )


def load_real_pairs(
    cfg: type[BijectiveConfig],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load and concatenate all paired (voice, traj) embeddings.

    Returns:
        voice_embs: (N_real, VOICE_DIM)
        traj_embs:  (N_real, TRAJ_DIM)
    """
    voice_list, traj_list = [], []
    for tower in cfg.TOWERS:
        result = _load_tower(
            tower, cfg.VOICE_EMBEDDING_DIR, cfg.TRAJ_EMBEDDING_DIR, cfg.VOICE_MODEL
        )
        if result is None:
            continue
        v, t = result
        voice_list.append(v)
        traj_list.append(t)
        print(f"  {tower}: {len(v):,} pairs")

    voice_embs = np.concatenate(voice_list, axis=0)
    traj_embs  = np.concatenate(traj_list,  axis=0)
    print(f"\n  Total real pairs: {len(voice_embs):,}  "
          f"| voice {voice_embs.shape[1]}D  traj {traj_embs.shape[1]}D\n")
    return voice_embs, traj_embs


# ---------------------------------------------------------------------------
# Synthetic sample generation
# ---------------------------------------------------------------------------

def _uniform_in_bbox(
    real_embs: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n points uniformly within the per-dimension bounding box of real_embs."""
    lo = real_embs.min(axis=0)   # (D,)
    hi = real_embs.max(axis=0)   # (D,)
    return (rng.random((n, real_embs.shape[1])) * (hi - lo) + lo).astype(np.float32)


def _noise_augmented(
    real_embs: np.ndarray,
    n: int,
    noise_std_factor: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Draw n samples by adding Gaussian noise around randomly chosen real embeddings.
    std per dimension = noise_std_factor × std of that dimension in the real data.
    """
    per_dim_std = real_embs.std(axis=0) * noise_std_factor + 1e-8  # (D,)
    idx = rng.integers(0, len(real_embs), size=n)
    noise = rng.standard_normal((n, real_embs.shape[1])).astype(np.float32) * per_dim_std
    return real_embs[idx] + noise


def create_synthetic_samples(
    real_embs: np.ndarray,
    n_uniform: int,
    n_noise: int,
    noise_std_factor: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Combine uniform bounding-box samples and noise-augmented samples."""
    parts = []
    if n_uniform > 0:
        parts.append(_uniform_in_bbox(real_embs, n_uniform, rng))
    if n_noise > 0:
        parts.append(_noise_augmented(real_embs, n_noise, noise_std_factor, rng))
    return np.concatenate(parts, axis=0) if parts else np.empty((0, real_embs.shape[1]), dtype=np.float32)


# ---------------------------------------------------------------------------
# FFNN inference on a batch of inputs
# ---------------------------------------------------------------------------

@torch.no_grad()
def project_through_ffnn(
    embs: np.ndarray,
    model: nn.Module,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """
    Run embs through a frozen FFNN in batches.
    Returns the RAW (unnormalised) joint embeddings (N, JOINT_DIM).
    """
    out = []
    for start in range(0, len(embs), batch_size):
        x = torch.from_numpy(embs[start:start + batch_size]).to(device)
        out.append(model(x).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def create_bijective_dataset(
    cfg: type[BijectiveConfig] = BijectiveConfig,
    device: torch.device | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Build the full training dataset for bijective RealNVP learning.

    Returns
    -------
    voice_embs_all  : (N_v, VOICE_DIM)   first n_real rows are paired with traj
    voice_joints_all: (N_v, JOINT_DIM)
    traj_embs_all   : (N_t, TRAJ_DIM)    first n_real rows are paired with voice
    traj_joints_all : (N_t, JOINT_DIM)
    n_real          : int — number of real paired samples at the head of both arrays
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed if seed is not None else cfg.SEED)

    print("=" * 60)
    print("Loading contrastive projectors ...")
    voice_proj, traj_proj = load_contrastive_projectors(cfg, device)
    print(f"  voice_proj: {sum(p.numel() for p in voice_proj.parameters()):,} params")
    print(f"  traj_proj:  {sum(p.numel() for p in traj_proj.parameters()):,} params")

    print("\nLoading real paired embeddings ...")
    voice_real, traj_real = load_real_pairs(cfg)
    n_real = len(voice_real)

    # --- Synthetic samples ---
    print(f"Generating synthetic voice samples  "
          f"(uniform={cfg.N_SYNTHETIC_UNIFORM:,}  noise={cfg.N_SYNTHETIC_NOISE:,}) ...")
    voice_synth = create_synthetic_samples(
        voice_real, cfg.N_SYNTHETIC_UNIFORM, cfg.N_SYNTHETIC_NOISE,
        cfg.NOISE_STD_FACTOR, rng,
    )

    print(f"Generating synthetic traj  samples  "
          f"(uniform={cfg.N_SYNTHETIC_UNIFORM:,}  noise={cfg.N_SYNTHETIC_NOISE:,}) ...")
    traj_synth = create_synthetic_samples(
        traj_real, cfg.N_SYNTHETIC_UNIFORM, cfg.N_SYNTHETIC_NOISE,
        cfg.NOISE_STD_FACTOR, rng,
    )

    # --- Concatenate real + synthetic ---
    voice_embs_all = np.concatenate([voice_real, voice_synth], axis=0)
    traj_embs_all  = np.concatenate([traj_real,  traj_synth],  axis=0)

    # --- Project to joint space through frozen FFNN ---
    print(f"\nProjecting voice embeddings -> joint space  ({len(voice_embs_all):,} samples) ...")
    voice_joints_all = project_through_ffnn(
        voice_embs_all, voice_proj, device, cfg.SYNTH_BATCH_SIZE
    )

    print(f"Projecting traj  embeddings -> joint space  ({len(traj_embs_all):,} samples) ...")
    traj_joints_all = project_through_ffnn(
        traj_embs_all, traj_proj, device, cfg.SYNTH_BATCH_SIZE
    )

    print(f"\nDataset ready:")
    print(f"  voice: {voice_embs_all.shape}  ->  joint: {voice_joints_all.shape}")
    print(f"  traj:  {traj_embs_all.shape}   ->  joint: {traj_joints_all.shape}")
    print(f"  paired real samples: {n_real:,} (head of both arrays)\n")

    return voice_embs_all, voice_joints_all, traj_embs_all, traj_joints_all, n_real


# ---------------------------------------------------------------------------
# Quick dataset statistics (optional, call before training)
# ---------------------------------------------------------------------------

def print_dataset_stats(
    voice_embs: np.ndarray,
    voice_joints: np.ndarray,
    traj_embs: np.ndarray,
    traj_joints: np.ndarray,
    n_real: int,
) -> None:
    """Print min / max / mean / std for embeddings and their joint projections."""
    print("=" * 60)
    print("Dataset statistics")
    print("=" * 60)
    for name, arr in [
        ("voice_emb  (all)", voice_embs),
        ("voice_emb  (real)", voice_embs[:n_real]),
        ("voice_joint (all)", voice_joints),
        ("traj_emb   (all)", traj_embs),
        ("traj_emb   (real)", traj_embs[:n_real]),
        ("traj_joint  (all)", traj_joints),
    ]:
        print(f"  {name:<22}  shape={arr.shape}  "
              f"min={arr.min():.3f}  max={arr.max():.3f}  "
              f"mean={arr.mean():.3f}  std={arr.std():.3f}")
    print()
