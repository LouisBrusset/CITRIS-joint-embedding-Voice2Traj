import json
from pathlib import Path
from typing import Dict, List, cast

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config_voice import Config


class VoiceH5Dataset(Dataset):
    """
    Reads ATC voice samples from a list of H5 shards (one tower).

    Each shard has four datasets:
      - waveforms      : (N,) object → variable-length int16 numpy arrays at 16 kHz
      - metadata_json  : (N,) object → JSON bytes with per-sample metadata
      - sample_indices : (N,) int32
      - trajectories   : (N, 14, 7) float32

    Waveforms are normalised to float32 and padded / truncated to
    ``max_audio_samples`` so all items in a batch share the same length.
    """

    def __init__(
        self,
        shard_paths: List[Path],
        max_audio_samples: int = Config.MAX_AUDIO_SAMPLES,
    ) -> None:
        self.shard_paths = shard_paths
        self.max_audio_samples = max_audio_samples

        # Build a flat index: list of (shard_path, position_in_shard)
        self._index: List[tuple] = []
        n_skipped = 0
        for path in shard_paths:
            with h5py.File(path, "r") as f:
                meta_ds = cast(h5py.Dataset, f["metadata_json"])
                n = int(cast(h5py.Dataset, f["sample_indices"]).shape[0])
                for pos in range(n):
                    raw = meta_ds[pos]
                    if raw:  # skip entries with empty metadata
                        self._index.append((path, pos))
                    else:
                        n_skipped += 1
        if n_skipped:
            print(f"[dataset] Skipped {n_skipped} entries with empty metadata_json")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict:
        path, pos = self._index[idx]
        with h5py.File(path, "r") as f:
            raw_wave: np.ndarray = cast(h5py.Dataset, f["waveforms"])[pos]    # int16
            meta_raw = cast(h5py.Dataset, f["metadata_json"])[pos]

        # Normalise int16 → float32
        waveform = raw_wave.astype(np.float32) / 32768.0

        # original_length: actual number of samples, capped at max_audio_samples.
        # Used downstream to avoid mean-pooling silence padding frames.
        original_length = min(len(waveform), self.max_audio_samples)

        # Pad or truncate to fixed length
        n = len(waveform)
        if n >= self.max_audio_samples:
            waveform = waveform[: self.max_audio_samples]
        else:
            waveform = np.pad(waveform, (0, self.max_audio_samples - n))

        # Decode metadata JSON — h5py dtype=object can yield bytes, numpy.bytes_,
        # str, or numpy scalar depending on the version; handle all cases.
        if isinstance(meta_raw, (bytes, bytearray)):
            meta_str: str = meta_raw.decode("utf-8")
        elif isinstance(meta_raw, str):
            meta_str = meta_raw
        elif hasattr(meta_raw, "decode"):        # numpy.bytes_
            meta_str = meta_raw.decode("utf-8")
        elif hasattr(meta_raw, "item"):          # 0-d numpy scalar → unwrap
            inner = meta_raw.item()
            meta_str = inner.decode("utf-8") if isinstance(inner, (bytes, bytearray)) else str(inner)
        else:
            meta_str = str(meta_raw)

        meta: Dict = json.loads(meta_str)

        return {
            "waveform": torch.from_numpy(waveform),        # (max_audio_samples,)
            "original_length": original_length,            # samples before padding
            "metadata_json": meta_str,
            "sample_index": int(meta["sample_index"]),
            "source_frequency": meta["source_frequency"],
        }


def _collect_shards(tower: str, input_dir: Path) -> List[Path]:
    tower_dir = input_dir / tower
    if not tower_dir.exists():
        raise FileNotFoundError(f"Tower directory not found: {tower_dir}")
    shards = sorted(tower_dir.glob("shard_*.h5"))
    if not shards:
        raise FileNotFoundError(f"No shard files found in {tower_dir}")
    return shards


def create_voice_dataloader(
    tower: str,
    input_dir: Path = Config.INPUT_DIR,
    batch_size: int = Config.BATCH_SIZE,
    max_audio_samples: int = Config.MAX_AUDIO_SAMPLES,
) -> DataLoader:
    """Return a DataLoader for one ATC tower."""
    shards = _collect_shards(tower, input_dir)
    dataset = VoiceH5Dataset(shards, max_audio_samples=max_audio_samples)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,      # h5py + multiprocessing needs careful handling; keep simple
        pin_memory=True,
        drop_last=False,
    )


def create_all_voice_dataloaders(
    input_dir: Path = Config.INPUT_DIR,
    tower_names: List[str] = Config.TOWER_NAMES_LIST,
    batch_size: int = Config.BATCH_SIZE,
    max_audio_samples: int = Config.MAX_AUDIO_SAMPLES,
) -> Dict[str, DataLoader]:
    """Return one DataLoader per tower, skipping any tower directory that is missing."""
    loaders: Dict[str, DataLoader] = {}
    for tower in tower_names:
        try:
            loaders[tower] = create_voice_dataloader(
                tower,
                input_dir=input_dir,
                batch_size=batch_size,
                max_audio_samples=max_audio_samples,
            )
        except FileNotFoundError as exc:
            print(f"[loader] Skipping {tower}: {exc}")
    return loaders
