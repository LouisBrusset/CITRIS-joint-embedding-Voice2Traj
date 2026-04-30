"""data_loading.py — Paired voice/traj embeddings for the ablation study."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


def load_tower_pairs(
    tower: str,
    voice_dir: Path,
    traj_dir: Path,
    voice_model: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Load aligned (voice_embs, traj_embs) for one tower.

    Returns:
        voice_embs : (N_paired, VOICE_DIM)  float32
        traj_embs  : (N_paired, TRAJ_DIM)   float32  (flattened)
    or None if no pairs found.
    """
    voice_path     = voice_dir / f"{tower}_embeddings_{voice_model}_meanpooled.h5"
    traj_emb_path  = traj_dir / tower / "embeddings.npy"
    traj_meta_path = traj_dir / tower / "metadata.npz"

    if not voice_path.exists() or not traj_emb_path.exists():
        print(f"  [SKIP] {tower}: missing files")
        return None

    with h5py.File(voice_path, "r") as f:
        voice_embs    = np.array(f["embeddings"][:],     dtype=np.float32)
        voice_indices = np.array(f["sample_indices"][:])

    traj_embs_all = np.load(traj_emb_path)
    traj_meta     = np.load(traj_meta_path, allow_pickle=True)
    traj_indices  = traj_meta["sample_indices"]

    traj_idx_map: dict[int, int] = {
        int(idx): row for row, idx in enumerate(traj_indices) if int(idx) != -1
    }

    paired_voice, paired_traj = [], []
    for v_row, s_idx in enumerate(voice_indices):
        t_row = traj_idx_map.get(int(s_idx))
        if t_row is not None:
            paired_voice.append(voice_embs[v_row])
            paired_traj.append(traj_embs_all[t_row].reshape(-1))  # flatten (14,128)→(1792,)

    if not paired_voice:
        return None

    return (
        np.array(paired_voice, dtype=np.float32),
        np.array(paired_traj,  dtype=np.float32),
    )


def load_all_pairs(
    towers: list[str],
    voice_dir: Path,
    traj_dir: Path,
    voice_model: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load and concatenate paired embeddings across all towers.

    Returns:
        voice_all : (N_total, VOICE_DIM)
        traj_all  : (N_total, TRAJ_DIM)
    """
    voice_list, traj_list = [], []
    for tower in towers:
        result = load_tower_pairs(tower, voice_dir, traj_dir, voice_model)
        if result is None:
            continue
        v, t = result
        voice_list.append(v)
        traj_list.append(t)
        print(f"  {tower}: {len(v):,} pairs")

    if not voice_list:
        raise RuntimeError("No paired samples found. Check VOICE_EMBEDDING_DIR and TRAJ_EMBEDDING_DIR.")

    voice_all = np.concatenate(voice_list, axis=0)
    traj_all  = np.concatenate(traj_list,  axis=0)
    print(f"\n  Total: {len(voice_all):,} paired samples "
          f"| voice={voice_all.shape[1]}D  traj={traj_all.shape[1]}D\n")
    return voice_all, traj_all
