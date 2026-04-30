"""
traj_to_sentence.py — End-to-end smoke test for the voice retrieval pipeline.

Picks a random trajectory embedding from the dataset, runs it through the
VoiceRetrievalPipeline, and prints the retrieved ATC transcription alongside
the ground-truth transcription (when the paired voice file is available).

Usage:
    uv run python -m tests.traj_to_sentence
    uv run python -m tests.traj_to_sentence --tower koak_norcal_app --k 3 --metric l2 --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import h5py
import numpy as np

from joint_embedding_voice2traj.training.next_sentence_prediction import (
    NSPConfig,
    VoiceRetrievalPipeline,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _available_towers(cfg: type[NSPConfig]) -> list[str]:
    """Return towers that have both traj embeddings and voice H5 files on disk."""
    available = []
    for tower in cfg.TOWERS:
        traj_ok = (cfg.TRAJ_EMBEDDING_DIR / tower / "embeddings.npy").exists()
        if traj_ok:
            available.append(tower)
    return available


def _load_random_sample(
    tower: str, cfg: type[NSPConfig], rng: random.Random
) -> tuple[np.ndarray, int]:
    """
    Load a random trajectory embedding from *tower*.

    Returns:
        traj_emb   : (14, 128) float32 — MAE encoder output
        sample_idx : matching sample_index (used to look up ground-truth)
    """
    emb_path  = cfg.TRAJ_EMBEDDING_DIR / tower / "embeddings.npy"
    meta_path = cfg.TRAJ_EMBEDDING_DIR / tower / "metadata.npz"

    embs = np.load(emb_path)                                  # (N, 14, 128)
    meta = np.load(meta_path, allow_pickle=True)
    sample_indices: np.ndarray = meta["sample_indices"]       # (N,)

    i = rng.randrange(len(embs))
    return embs[i].astype(np.float32), int(sample_indices[i])


def _find_ground_truth(
    sample_idx: int, tower: str, cfg: type[NSPConfig]
) -> str | None:
    """
    Look up the ground-truth ATC transcription for *sample_idx* in the
    meanpooled voice H5 file for *tower*.  Returns None if not found.
    """
    h5_path = (
        cfg.VOICE_EMBEDDING_DIR
        / f"{tower}_embeddings_{cfg.VOICE_MODEL}_meanpooled.h5"
    )
    if not h5_path.exists():
        return None

    with h5py.File(h5_path, "r") as f:
        voice_indices: np.ndarray = np.array(f["sample_indices"][:])
        metadata_ds = f["metadata_json"]

        matches = np.where(voice_indices == sample_idx)[0]
        if len(matches) == 0:
            return None

        row = int(matches[0])
        raw = metadata_ds[row]

    # Decode bytes / str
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

    try:
        meta = json.loads(meta_str)
        return meta.get("transcription_text", None)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Traj → sentence retrieval demo")
    parser.add_argument("--tower",  default=None,     help="Tower name (random if omitted)")
    parser.add_argument("--k",      type=int, default=NSPConfig.TOP_K,
                        help="Number of nearest neighbours to retrieve")
    parser.add_argument("--metric", default=NSPConfig.DISTANCE_METRIC,
                        choices=["cosine", "l2"], help="kNN distance metric")
    parser.add_argument("--mode",   default="ffnn",
                        choices=["ffnn", "double_realnvp"],
                        help="ffnn: FFNN proj + voice RealNVP  |  double_realnvp: two RealNVPs")
    parser.add_argument("--seed",   type=int, default=None, help="Random seed")
    args = parser.parse_args()

    # ── Config ──────────────────────────────────────────────────────────
    class RunConfig(NSPConfig):
        USE_FFNN_PROJ: bool = (args.mode == "ffnn")

    rng = random.Random(args.seed)

    # ── Tower selection ─────────────────────────────────────────────────
    towers = _available_towers(RunConfig)
    if not towers:
        raise RuntimeError(
            f"No trajectory embedding files found under {RunConfig.TRAJ_EMBEDDING_DIR}.\n"
            "Run the trajectory feature inference first."
        )

    if args.tower is not None:
        if args.tower not in towers:
            raise ValueError(
                f"Tower '{args.tower}' not available.  Available: {towers}"
            )
        tower = args.tower
    else:
        tower = rng.choice(towers)

    print(f"\n{'='*60}")
    print(f"  Tower  : {tower}")
    print(f"  Mode   : {args.mode}  |  metric: {args.metric}  |  top-k: {args.k}")
    print(f"{'='*60}\n")

    # ── Sample ──────────────────────────────────────────────────────────
    traj_emb, sample_idx = _load_random_sample(tower, RunConfig, rng)
    print(f"Random sample   : index={sample_idx}   traj_emb shape={traj_emb.shape}")

    # ── Ground truth (if the voice pair exists) ──────────────────────────
    gt = _find_ground_truth(sample_idx, tower, RunConfig)
    if gt is not None:
        print(f"Ground truth    : \"{gt}\"")
    else:
        print("Ground truth    : (no paired voice embedding found for this sample)")

    # ── Pipeline ─────────────────────────────────────────────────────────
    print()
    pipeline = VoiceRetrievalPipeline(cfg=RunConfig)
    results  = pipeline.retrieve(traj_emb, top_k=args.k, metric=args.metric)
    result   = results[0]

    print(f"\n{'─'*60}")
    print(f"  Retrieved transcription(s)")
    print(f"{'─'*60}")
    for rank, (text, dist, sidx, tw) in enumerate(
        zip(result.transcriptions, result.distances, result.sample_indices, result.towers),
        start=1,
    ):
        print(f"  [{rank}] distance={dist:.4f}  sample={sidx}  tower={tw}")
        print(f"      \"{text}\"")
    print(f"{'─'*60}\n")

    print(f"Voice embedding  : shape={result.voice_embedding.shape}  "
          f"norm={float(np.linalg.norm(result.voice_embedding)):.4f}")


if __name__ == "__main__":
    main()
