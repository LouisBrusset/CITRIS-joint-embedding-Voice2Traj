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

def _encode_batch_wav2vec2(
    encoder,
    waveforms: torch.Tensor,
    original_lengths: torch.Tensor,
) -> np.ndarray:
    """
    waveforms        : (B, max_audio_samples) float32, already padded by the dataset.
    original_lengths : (B,) int — samples before zero-padding (capped at max_audio_samples).

    TIME_MEAN_POOL=False → returns (B, T_fixed, 1024)  [full sequence, padded audio]
    TIME_MEAN_POOL=True  → returns (B, 1024)            [mean over real speech frames only]
    """
    if not Config.TIME_MEAN_POOL:
        audio_list: List[np.ndarray] = [waveforms[i].numpy() for i in range(len(waveforms))]
        embeddings: torch.Tensor = encoder.encode_batch(
            audio_list,
            sampling_rate=Config.SAMPLE_RATE,
            pad_to_duration_s=Config.MAX_AUDIO_DURATION_S,
        )
        return embeddings.numpy()                        # (B, T_fixed, 1024)

    # TIME_MEAN_POOL=True: encode each clip at its real length (no silence padding),
    # then mean-pool over the actual speech frames.
    # Wav2Vec2 CNN first kernel = 10; require ≥ 400 samples for a meaningful embedding.
    _MIN_SAMPLES = 400
    results = []
    for i in range(len(waveforms)):
        n = int(original_lengths[i].item())
        if n < _MIN_SAMPLES:
            print(f"\n[warn] clip too short ({n} samples < {_MIN_SAMPLES}), using zero embedding")
            results.append(np.zeros(Config.WAV2VEC_EMBEDDING_DIM, dtype=np.float32))
            continue
        audio = waveforms[i].numpy()[:n]                # strip silence padding
        out = encoder.encode(audio_array=audio, sampling_rate=Config.SAMPLE_RATE)
        rep = out["representation"].squeeze(0).numpy()  # (T_i, 1024)
        results.append(rep.mean(axis=0))                # (1024,)
    return np.stack(results, axis=0)                    # (B, 1024)


def _encode_batch_whisper(
    encoder,
    waveforms: torch.Tensor,
    **_,  # original_lengths not used — Whisper always pads to 30 s internally
) -> np.ndarray:
    """
    waveforms : (B, max_audio_samples) float32.

    TIME_MEAN_POOL=False → returns (B, 1500, d_model)
    TIME_MEAN_POOL=True  → returns (B, d_model)
    Whisper always pads to 30 s internally, so original_lengths has no effect here.
    """
    results = []
    for i in range(len(waveforms)):
        audio = waveforms[i].numpy()
        out = encoder.encode(audio_array=audio, sampling_rate=Config.SAMPLE_RATE)
        rep = out["representation"].numpy()              # (1, 1500, d_model)
        if Config.TIME_MEAN_POOL:
            results.append(rep.squeeze(0).mean(axis=0)) # (d_model,)
        else:
            results.append(rep.squeeze(0))               # (1500, d_model)
    return np.stack(results, axis=0)                     # (B, d_model) or (B, 1500, d_model)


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

    # Embeddings are streamed to temp .npy files (one per batch) to avoid OOM.
    # Indices and metadata are tiny and stay in RAM.
    temp_dir: Path = config.TEMP_DIR / config.MODEL / tower
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_files: List[Path] = []
    all_indices: List[int] = []
    all_metadata: List[bytes] = []

    try:
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(loader, desc=tower, unit="batch")):
                waveforms: torch.Tensor = batch["waveform"]
                original_lengths: torch.Tensor = batch["original_length"]
                indices: List[int] = batch["sample_index"].tolist()
                meta_jsons: List[str] = batch["metadata_json"]

                emb = encode_fn(encoder, waveforms, original_lengths=original_lengths)

                tmp = temp_dir / f"batch_{batch_idx:05d}.npy"
                np.save(tmp, emb)
                temp_files.append(tmp)
                all_indices.extend(indices)
                all_metadata.extend([m.encode("utf-8") for m in meta_jsons])

        # Assemble final H5 by loading one temp file at a time
        print(f"[inference] {tower}: writing H5…")
        D = config.WAV2VEC_EMBEDDING_DIM if config.MODEL == "wav2vec2" else config.WHISPER_EMBEDDING_DIM
        emb_shape = (n_total, D) if config.TIME_MEAN_POOL else (
            n_total,
            config.WAV2VEC_T_FIXED if config.MODEL == "wav2vec2" else config.WHISPER_T_FIXED,
            D,
        )
        indices_arr = np.array(all_indices, dtype=np.int32)
        dt_vlen = h5py.special_dtype(vlen=bytes)
        with h5py.File(output_path, "w") as f:
            ds_emb = f.create_dataset(
                "embeddings",
                shape=emb_shape,
                dtype=np.float32,
                compression="gzip",
                compression_opts=4,
            )
            f.create_dataset("sample_indices", data=indices_arr)
            ds_meta = f.create_dataset("metadata_json", shape=(n_total,), dtype=dt_vlen)
            for i, m in enumerate(all_metadata):
                ds_meta[i] = m
            f.attrs["model"] = config.MODEL
            f.attrs["max_audio_duration_s"] = config.MAX_AUDIO_DURATION_S
            f.attrs["embedding_shape"] = list(emb_shape)

            ptr = 0
            for tmp in temp_files:
                chunk = np.load(tmp)
                B = chunk.shape[0]
                ds_emb[ptr:ptr + B] = chunk
                ptr += B
                tmp.unlink()

    except Exception:
        for tmp in temp_files:
            if tmp.exists():
                tmp.unlink()
        raise

    finally:
        if temp_dir.exists() and not any(temp_dir.iterdir()):
            temp_dir.rmdir()

    print(f"[inference] Saved {emb_shape} → {output_path}")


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
