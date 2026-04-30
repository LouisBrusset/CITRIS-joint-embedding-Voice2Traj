"""
build_lookup_table.py — One-time script to build the voice embedding lookup table.

For each training sample in the voice embedding H5 files (meanpooled), this script
extracts the voice embedding and the ATC transcription text from the metadata JSON,
then saves the result as a compressed .npz archive.

Output .npz keys:
  embeddings    : float32 (N, VOICE_DIM) — meanpooled voice embeddings
  transcriptions: object  (N,)           — ATC transcription strings
  sample_indices: int32   (N,)           — sample_index for cross-referencing
  towers        : object  (N,)           — tower name per entry

Usage (run once before using the pipeline):
    python -m joint_embedding_voice2traj.training.next_sentence_prediction.build_lookup_table
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import h5py
import numpy as np
from tqdm import tqdm

from joint_embedding_voice2traj.training.next_sentence_prediction.config_nsp import NSPConfig


# ---------------------------------------------------------------------------
# Metadata decoding helper (mirrors loader_creation.py)
# ---------------------------------------------------------------------------

def _decode_metadata(raw) -> dict:
    if isinstance(raw, (bytes, bytearray)):
        meta_str = raw.decode("utf-8")
    elif isinstance(raw, str):
        meta_str = raw
    elif hasattr(raw, "decode"):
        meta_str = raw.decode("utf-8")
    elif hasattr(raw, "item"):
        inner = raw.item()
        meta_str = inner.decode("utf-8") if isinstance(inner, (bytes, bytearray)) else str(inner)
    else:
        meta_str = str(raw)
    return json.loads(meta_str)


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_lookup_table(cfg: type[NSPConfig] = NSPConfig) -> None:
    """
    Build and save the lookup table from all training voice embedding H5 files.

    Reads each tower's meanpooled voice embedding file, pairs each embedding with
    the ``transcription_text`` field from the stored metadata JSON, and writes the
    result to ``cfg.LOOKUP_TABLE_PATH`` as a compressed .npz file.

    Call this function exactly once after the voice feature inference has completed.
    """
    all_embeddings: List[np.ndarray] = []
    all_transcriptions: List[str] = []
    all_sample_indices: List[int] = []
    all_towers: List[str] = []

    n_skipped = 0

    for tower in tqdm(cfg.TOWERS, desc="Building lookup table — towers"):
        h5_path = (
            cfg.VOICE_EMBEDDING_DIR
            / f"{tower}_embeddings_{cfg.VOICE_MODEL}_meanpooled.h5"
        )

        if not h5_path.exists():
            print(f"  [SKIP] {tower}: file not found — {h5_path}")
            continue

        with h5py.File(h5_path, "r") as f:
            embeddings: np.ndarray = np.array(f["embeddings"][:], dtype=np.float32)
            sample_indices: np.ndarray = np.array(f["sample_indices"][:], dtype=np.int32)
            metadata_ds: h5py.Dataset = f["metadata_json"]  # type: ignore[assignment]
            n = len(embeddings)

            n_tower_ok = 0
            for i in range(n):
                try:
                    meta = _decode_metadata(metadata_ds[i])
                    transcription: str = meta.get("transcription_text", "")
                    all_embeddings.append(embeddings[i])
                    all_transcriptions.append(transcription)
                    all_sample_indices.append(int(sample_indices[i]))
                    all_towers.append(tower)
                    n_tower_ok += 1
                except Exception as exc:
                    n_skipped += 1
                    print(f"  [WARN] {tower}[{i}]: parse error — {exc}")

        print(f"  {tower}: {n_tower_ok:,} entries added")

    if not all_embeddings:
        raise RuntimeError(
            "No entries found. Check that VOICE_EMBEDDING_DIR and TOWERS are correct."
        )

    if n_skipped:
        print(f"\n[warn] {n_skipped} entries skipped due to parsing errors.")

    emb_arr = np.stack(all_embeddings, axis=0)            # (N, VOICE_DIM)
    trans_arr = np.array(all_transcriptions, dtype=object) # (N,) — variable-length str
    sidx_arr = np.array(all_sample_indices, dtype=np.int32)
    towers_arr = np.array(all_towers, dtype=object)

    out_path: Path = cfg.LOOKUP_TABLE_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embeddings=emb_arr,
        transcriptions=trans_arr,
        sample_indices=sidx_arr,
        towers=towers_arr,
    )

    print(
        f"\nLookup table saved: {len(emb_arr):,} entries  "
        f"| shape {emb_arr.shape}  → {out_path}"
    )


if __name__ == "__main__":
    build_lookup_table(NSPConfig)
