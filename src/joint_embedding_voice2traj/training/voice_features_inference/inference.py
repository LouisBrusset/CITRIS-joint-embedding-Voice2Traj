"""
Voice features inference pipeline.

Reads ATC audio from H5 shards (INPUT_DIR/<tower>/shard_*.h5), encodes each clip
with the configured model (Wav2Vec2 or Whisper), and saves the fixed-size embeddings
to OUTPUT_DIR/<tower>_embeddings_<model>.h5.

Output H5 structure (one file per tower):
  embeddings     : float32 (N, T_fixed, D)  — encoder last hidden states
  sample_indices : int32   (N,)
  metadata_json  : bytes   (N,)             — original JSON metadata per clip

Run directly:
    python -m joint_embedding_voice2traj.training.voice_features_inference.inference
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import h5py
import numpy as np
import torch
from tqdm import tqdm

from .config_voice import Config
from .loader_creation import create_all_voice_dataloaders


# ── model loading ──────────────────────────────────────────────────────────────

def _load_wav2vec2_encoder(config: type[Config]) -> object:
    from joint_embedding_voice2traj.model.wav2vect import ATCEncoder
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[inference] Loading Wav2Vec2 on {device}")
    return ATCEncoder(
        model_id=config.WAV2VEC_MODEL_ID,
        device=device,
    )


def _load_whisper_encoder(config: type[Config]) -> object:
    from joint_embedding_voice2traj.model.whisper import ATCWhisperEncoder
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[inference] Loading Whisper ({config.WHISPER_BACKEND}) on {device}")
    return ATCWhisperEncoder(
        model_id=config.WHISPER_MODEL_ID,
        device=device,
        backend=config.WHISPER_BACKEND,  # type: ignore[arg-type]
    )


# ── per-batch encoding ─────────────────────────────────────────────────────────

def _encode_batch_wav2vec2(encoder, waveforms: torch.Tensor) -> np.ndarray:
    """
    waveforms : (B, max_audio_samples) float32 tensor (already padded).
    Returns   : (B, T_fixed, 1024) float32 numpy array.
    """
    audio_list: List[np.ndarray] = [waveforms[i].numpy() for i in range(len(waveforms))]
    # Waveforms are already at 16 kHz and padded — pass sampling_rate=16000,
    # pad_to_duration_s matching what the dataset already did (no extra padding).
    embeddings: torch.Tensor = encoder.encode_batch(
        audio_list,
        sampling_rate=Config.SAMPLE_RATE,
        pad_to_duration_s=Config.MAX_AUDIO_DURATION_S,
    )
    return embeddings.numpy()


def _encode_batch_whisper(encoder, waveforms: torch.Tensor) -> np.ndarray:
    """
    waveforms : (B, max_audio_samples) float32 tensor (already padded).
    Returns   : (B, 1500, d_model) float32 numpy array.
    """
    results = []
    for i in range(len(waveforms)):
        audio = waveforms[i].numpy()
        out = encoder.encode(
            audio_array=audio,
            sampling_rate=Config.SAMPLE_RATE,
        )
        results.append(out["representation"].numpy())   # (1, 1500, d_model)
    return np.concatenate(results, axis=0)              # (B, 1500, d_model)


# ── per-tower inference ────────────────────────────────────────────────────────

def _run_tower(
    tower: str,
    encoder,
    encode_fn,
    config: type[Config],
) -> None:
    output_path: Path = config.output_path(tower)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        print(f"[inference] {tower}: already done, skipping ({output_path.name})")
        return

    loader = create_all_voice_dataloaders(
        input_dir=config.INPUT_DIR,
        tower_names=[tower],
        batch_size=config.BATCH_SIZE,
        max_audio_samples=config.MAX_AUDIO_SAMPLES,
    ).get(tower)

    if loader is None:
        print(f"[inference] No data for tower {tower}, skipping.")
        return

    n_total = len(loader.dataset)  # type: ignore[arg-type]
    print(f"[inference] {tower}: {n_total} samples → {output_path.name}")

    all_embeddings: List[np.ndarray] = []
    all_indices: List[int] = []
    all_metadata: List[bytes] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=tower, unit="batch"):
            waveforms: torch.Tensor = batch["waveform"]
            indices: List[int] = batch["sample_index"].tolist()
            meta_jsons: List[str] = batch["metadata_json"]

            emb = encode_fn(encoder, waveforms)           # (B, T, D)
            all_embeddings.append(emb)
            all_indices.extend(indices)
            all_metadata.extend([m.encode("utf-8") for m in meta_jsons])

    embeddings_arr = np.concatenate(all_embeddings, axis=0)   # (N, T, D)
    indices_arr = np.array(all_indices, dtype=np.int32)

    dt_vlen = h5py.special_dtype(vlen=bytes)
    with h5py.File(output_path, "w") as f:
        f.create_dataset("embeddings", data=embeddings_arr, compression="gzip", compression_opts=4)
        f.create_dataset("sample_indices", data=indices_arr)
        ds_meta = f.create_dataset("metadata_json", shape=(len(all_metadata),), dtype=dt_vlen)
        for i, m in enumerate(all_metadata):
            ds_meta[i] = m
        f.attrs["model"] = config.MODEL
        f.attrs["max_audio_duration_s"] = config.MAX_AUDIO_DURATION_S
        f.attrs["embedding_shape"] = list(embeddings_arr.shape)

    print(f"[inference] Saved {embeddings_arr.shape} → {output_path}")


# ── main entry point ───────────────────────────────────────────────────────────

def run_inference(config: type[Config] = Config) -> None:
    if config.MODEL == "wav2vec2":
        encoder = _load_wav2vec2_encoder(config)
        encode_fn = _encode_batch_wav2vec2
    elif config.MODEL == "whisper":
        encoder = _load_whisper_encoder(config)
        encode_fn = _encode_batch_whisper
    else:
        raise ValueError(f"Unknown model: {config.MODEL!r}. Choose 'wav2vec2' or 'whisper'.")

    for tower in tqdm(config.TOWER_NAMES_LIST, desc="towers", unit="tower"):
        _run_tower(tower, encoder, encode_fn, config)

    print("[inference] Done.")


if __name__ == "__main__":
    run_inference()
