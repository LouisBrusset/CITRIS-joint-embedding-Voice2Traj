"""
UMAP projection of voice embeddings.

Loads all available tower embedding H5 files (produced by the inference pipeline),
concatenates them, fits a 2-D UMAP, and saves the result as a .npz file containing:
  coords         : float32 (N, 2)  — 2-D UMAP coordinates
  tower_labels   : (N,)  str       — ATC tower name for each sample
  metadata_json  : (N,)  str       — full metadata JSON string per sample
  sample_indices : int32 (N,)      — original sample_index from the H5

Run:
    uv run python -m joint_embedding_voice2traj.features_projection.umap_projection
"""

from __future__ import annotations

from pathlib import Path
from typing import List, cast

import h5py
import numpy as np
import umap
from tqdm import tqdm

from .config_proj import ConfigProj


def load_embeddings(config: type[ConfigProj] = ConfigProj):
    """Load all available tower embeddings and return stacked arrays + metadata."""
    all_embeddings: List[np.ndarray] = []
    all_towers: List[str] = []
    all_metadata: List[str] = []
    all_indices: List[int] = []

    for tower in tqdm(config.TOWER_NAMES, desc="loading", unit="tower"):
        path = config.embedding_path(tower)
        if not path.exists():
            print(f"[umap] {tower}: file not found, skipping ({path.name})")
            continue

        with h5py.File(path, "r") as f:
            emb = cast(h5py.Dataset, f["embeddings"])[:]          # (N, D)
            indices = cast(h5py.Dataset, f["sample_indices"])[:]  # (N,)
            meta_ds = cast(h5py.Dataset, f["metadata_json"])
            n = emb.shape[0]
            meta_list = []
            for i in range(n):
                raw = meta_ds[i]
                if isinstance(raw, (bytes, bytearray)):
                    meta_list.append(raw.decode("utf-8"))
                elif hasattr(raw, "decode"):
                    meta_list.append(raw.decode("utf-8"))
                else:
                    meta_list.append(str(raw))

        all_embeddings.append(emb.astype(np.float32))
        all_towers.extend([tower] * n)
        all_metadata.extend(meta_list)
        all_indices.extend(indices.tolist())
        print(f"[umap] {tower}: loaded {n} samples")

    if not all_embeddings:
        raise FileNotFoundError(
            f"No embedding files found in {config.EMBEDDINGS_DIR}. "
            "Run the inference pipeline first."
        )

    embeddings = np.concatenate(all_embeddings, axis=0)   # (N_total, D)
    tower_labels = np.array(all_towers)
    metadata_json = np.array(all_metadata)
    sample_indices = np.array(all_indices, dtype=np.int32)

    print(f"[umap] Total: {embeddings.shape[0]} samples, dim={embeddings.shape[1]}")
    return embeddings, tower_labels, metadata_json, sample_indices


def run_umap(config: type[ConfigProj] = ConfigProj) -> Path:
    embeddings, tower_labels, metadata_json, sample_indices = load_embeddings(config)

    print(
        f"[umap] Fitting UMAP (n_neighbors={config.UMAP_N_NEIGHBORS}, "
        f"min_dist={config.UMAP_MIN_DIST}, metric={config.UMAP_METRIC})…"
    )
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=config.UMAP_N_NEIGHBORS,
        min_dist=config.UMAP_MIN_DIST,
        metric=config.UMAP_METRIC,
        random_state=config.UMAP_RANDOM_STATE,
        verbose=True,
    )
    coords = reducer.fit_transform(embeddings).astype(np.float32)  # (N, 2)

    output_path = config.projection_output_path()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        coords=coords,
        tower_labels=tower_labels,
        metadata_json=metadata_json,
        sample_indices=sample_indices,
    )
    print(f"[umap] Saved {coords.shape} → {output_path}")
    return output_path


if __name__ == "__main__":
    run_umap()
