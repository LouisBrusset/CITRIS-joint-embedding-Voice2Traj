"""
Classes for encoding ATC speech and decoding transcriptions using OpenAI Whisper.

Supports two encoder backends:
  - "faster-whisper" (default): CTranslate2-based — faster on CPU/CUDA.
  - "huggingface": uses transformers WhisperForConditionalGeneration — full PyTorch,
    gradient-friendly, supports per-layer hidden states.

The decoder always uses HuggingFace WhisperForConditionalGeneration so that raw
token logits are accessible in addition to the transcription.

Encoder representation shape: (batch, 1500, d_model) — always fixed because Whisper
internally pads / truncates all audio to exactly 30 seconds before encoding.

d_model per model size:
  tiny → 384  |  base → 512  |  small → 768  |  medium → 1024  |  large → 1280
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

import numpy as np
import torch
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

_TARGET_SR = 16_000

# ─── model-size mapping ───────────────────────────────────────────────────────

_HF_TO_FW: Dict[str, str] = {
    "openai/whisper-tiny":     "tiny",
    "openai/whisper-tiny.en":  "tiny.en",
    "openai/whisper-base":     "base",
    "openai/whisper-base.en":  "base.en",
    "openai/whisper-small":    "small",
    "openai/whisper-small.en": "small.en",
    "openai/whisper-medium":   "medium",
    "openai/whisper-medium.en":"medium.en",
    "openai/whisper-large":    "large",
    "openai/whisper-large-v2": "large-v2",
    "openai/whisper-large-v3": "large-v3",
}


# ─── private helpers ──────────────────────────────────────────────────────────

def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _local_model_dir(model_id: str, models_root: Optional[Union[str, Path]] = None) -> Path:
    root = Path(models_root) if models_root is not None else _project_root() / "models"
    return root / model_id.split("/")[-1]


def _resolve_hf_token() -> Optional[str]:
    if tok := os.getenv("HF_TOKEN"):
        return tok
    for p in [
        _project_root() / "huggingface_token.json",
        Path(__file__).resolve().parent / "huggingface_token.json",
    ]:
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, str) and data.strip():
            return data.strip()
        if isinstance(data, dict):
            for key in ("HF_TOKEN", "hf_token", "token", "huggingface_token"):
                v = data.get(key)
                if isinstance(v, str) and v.strip():
                    return v.strip()
    return None


def _hf_load(cls, source: str, **kwargs):
    tok = _resolve_hf_token()
    kw = {"token": tok, **kwargs} if tok else kwargs
    try:
        return cls.from_pretrained(source, **kw)
    except TypeError:
        if tok:
            return cls.from_pretrained(source, use_auth_token=tok, **kwargs)
        raise


def _load_and_save(cls, model_id: str, local_path: Path, **kwargs):
    """Load from local cache if present, otherwise download and persist."""
    if local_path.exists():
        try:
            return cls.from_pretrained(str(local_path), local_files_only=True, **kwargs)
        except (OSError, ValueError):
            pass
    obj = _hf_load(cls, model_id, **kwargs)
    local_path.mkdir(parents=True, exist_ok=True)
    obj.save_pretrained(str(local_path))
    return obj


def _load_audio(
    audio_path: Optional[str],
    audio_array: Optional[np.ndarray],
    sampling_rate: Optional[int],
) -> np.ndarray:
    """Return a float32 mono numpy array resampled to 16 kHz."""
    if audio_path is not None:
        waveform, sr = _torchaudio_or_ffmpeg(audio_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)
        audio = waveform.squeeze().numpy()
    elif audio_array is not None:
        if sampling_rate is None:
            raise ValueError("sampling_rate must be provided when using audio_array.")
        audio, sr = audio_array, sampling_rate
    else:
        raise ValueError("Either audio_path or audio_array must be provided.")

    if sr != _TARGET_SR:
        audio = (
            torchaudio.transforms.Resample(sr, _TARGET_SR)(
                torch.from_numpy(audio).float().unsqueeze(0)
            )
            .squeeze()
            .numpy()
        )
    return audio.astype(np.float32)


def _torchaudio_or_ffmpeg(path: str):
    try:
        return torchaudio.load(path)
    except RuntimeError:
        return _ffmpeg_load(path)


def _ffmpeg_load(path: str):
    import shutil
    import subprocess
    import tempfile
    import wave as _wave

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"No torchaudio backend to decode '{path}'. "
            "Install ffmpeg and add it to PATH."
        )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", path, "-f", "wav", tmp_path],
            check=True,
            capture_output=True,
        )
        with _wave.open(tmp_path, "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            fr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(sw, np.int16)
    data = np.frombuffer(raw, dtype=dtype).astype(np.float32) / float(np.iinfo(dtype).max)
    waveform = (
        torch.from_numpy(data.reshape(-1, n_ch).T)
        if n_ch > 1
        else torch.from_numpy(data[np.newaxis, :])
    )
    return waveform, fr


def _inject_hf_token_env() -> None:
    """Set HF_TOKEN in the environment from the resolved token (if not already set)."""
    if os.getenv("HF_TOKEN"):
        return
    tok = _resolve_hf_token()
    if tok:
        os.environ["HF_TOKEN"] = tok


def _fw_encode(fw_model, audio: np.ndarray) -> torch.Tensor:
    """Run faster-whisper encoder on a 16 kHz mono array. Returns (1, 1500, d_model).

    Audio is always padded / truncated to 30 s so the encoder output is fixed-size.
    """
    # Pad or truncate to exactly 30 s.
    target_samples = 30 * _TARGET_SR  # 480 000
    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)))
    else:
        audio = audio[:target_samples]

    features = fw_model.feature_extractor(audio)  # (n_mels, n_frames)
    # STFT center-padding can produce one extra frame; trim to the 3000 Whisper expects.
    if features.shape[-1] > 3000:
        features = features[..., :3000]

    encoder_out = fw_model.encode(features)  # ctranslate2.StorageView

    # np.array() uses the __array__ protocol exposed by ctranslate2 StorageView
    # (works on both CPU and CUDA outputs across ctranslate2 versions).
    arr = np.array(encoder_out, dtype=np.float32).copy()

    if arr.ndim == 2:
        arr = arr[np.newaxis]
    return torch.from_numpy(arr)


# ─── classes ──────────────────────────────────────────────────────────────────

class ATCWhisperEncoder:
    """
    Encodes ATC audio into Whisper encoder hidden states.

    Args:
        model_id: HuggingFace model ID (e.g. "openai/whisper-small").
        device: Torch device. Auto-detects CUDA if None.
        backend: "faster-whisper" (default, uses CTranslate2) or "huggingface".
        output_hidden_states: If True, encode() also returns all encoder layers.
            Not available with backend="faster-whisper".
        models_root: Directory for persisting downloaded model files.

    The returned representation always has shape (1, 1500, d_model) — fixed
    because Whisper pads / truncates every audio clip to 30 seconds internally.
    """

    def __init__(
        self,
        model_id: str = "openai/whisper-large-v3",
        device: Optional[torch.device] = None,
        backend: Literal["faster-whisper", "huggingface"] = "faster-whisper",
        output_hidden_states: bool = False,
        models_root: Optional[Union[str, Path]] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.backend = backend
        self.output_hidden_states = output_hidden_states
        self.local_path = _local_model_dir(model_id, models_root)

        if backend == "faster-whisper":
            try:
                from faster_whisper import WhisperModel as _FWModel
            except ImportError as e:
                raise ImportError(
                    "faster-whisper is not installed. "
                    "Run: pip install faster-whisper"
                ) from e
            if model_id not in _HF_TO_FW:
                raise ValueError(
                    f"Cannot map '{model_id}' to a faster-whisper size. "
                    f"Supported IDs: {list(_HF_TO_FW)}"
                )
            fw_device = "cuda" if self.device.type == "cuda" else "cpu"
            fw_compute = "float16" if self.device.type == "cuda" else "int8"
            # Always cache in the project models/ directory.
            download_root = str(self.local_path.parent)
            # faster-whisper uses huggingface_hub internally; inject the token
            # into the environment so private / gated models can be downloaded.
            _inject_hf_token_env()
            self._fw_model = _FWModel(
                _HF_TO_FW[model_id],
                device=fw_device,
                compute_type=fw_compute,
                download_root=download_root,
            )
            # No HuggingFace model needed for this backend
            self.model = None
            self.processor = None
        else:
            self.processor = _load_and_save(WhisperProcessor, model_id, self.local_path)
            self.model = _load_and_save(
                WhisperForConditionalGeneration, model_id, self.local_path
            )
            self.model.to(self.device).eval()
            self._fw_model = None

    @torch.no_grad()
    def encode(
        self,
        audio_path: Optional[str] = None,
        audio_array: Optional[np.ndarray] = None,
        sampling_rate: Optional[int] = None,
        return_hidden_states: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Encode audio into Whisper encoder hidden states.

        Args:
            audio_path: Path to an audio file.
            audio_array: Raw audio samples as a numpy array.
            sampling_rate: Sample rate of audio_array (required when using audio_array).
            return_hidden_states: Override the instance flag. Not available with
                backend="faster-whisper".

        Returns:
            Dict with keys:
              - "representation": tensor (1, 1500, d_model) — encoder last hidden state,
                always on CPU.
              - "hidden_states": tuple of tensors, one per encoder layer (only when
                return_hidden_states=True and backend="huggingface").
        """
        audio = _load_audio(audio_path, audio_array, sampling_rate)
        return_hs = return_hidden_states if return_hidden_states is not None else self.output_hidden_states

        if self.backend == "faster-whisper":
            if return_hs:
                raise ValueError(
                    "output_hidden_states is not supported with backend='faster-whisper'. "
                    "Switch to backend='huggingface'."
                )
            representation = _fw_encode(self._fw_model, audio)  # (1, 1500, d_model)
            return {"representation": representation}

        # HuggingFace backend
        inputs = self.processor(audio, sampling_rate=_TARGET_SR, return_tensors="pt")
        input_features = inputs.input_features.to(self.device)
        out = self.model.model.encoder(
            input_features,
            output_hidden_states=return_hs,
            return_dict=True,
        )
        result: Dict[str, torch.Tensor] = {"representation": out.last_hidden_state.cpu()}
        if return_hs:
            result["hidden_states"] = tuple(h.cpu() for h in out.hidden_states)
        return result

    def to(self, device: torch.device) -> "ATCWhisperEncoder":
        """Move the model to the specified device."""
        self.device = device
        if self.model is not None:
            self.model.to(device)
        return self


class ATCWhisperDecoder:
    """
    Decodes Whisper encoder hidden states into transcriptions and token logits.

    Always uses HuggingFace WhisperForConditionalGeneration so that per-token
    logits over the full vocabulary are accessible.

    Args:
        model_id: HuggingFace model ID.
        device: Torch device. Auto-detects CUDA if None.
        language: Target language code ("en", "fr", …). Pass None for auto-detect.
        model: Pre-loaded WhisperForConditionalGeneration (avoids double-loading when
            sharing with an ATCWhisperEncoder that uses the huggingface backend).
        processor: Pre-loaded WhisperProcessor (same rationale).
        models_root: Directory for persisting downloaded model files.
    """

    def __init__(
        self,
        model_id: str = "openai/whisper-large-v3",
        device: Optional[torch.device] = None,
        language: Optional[str] = "en",
        model: Optional[WhisperForConditionalGeneration] = None,
        processor: Optional[WhisperProcessor] = None,
        models_root: Optional[Union[str, Path]] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.language = language
        self.local_path = _local_model_dir(model_id, models_root)

        self.processor = processor or _load_and_save(
            WhisperProcessor, model_id, self.local_path
        )
        self.model = model or _load_and_save(
            WhisperForConditionalGeneration, model_id, self.local_path
        )
        self.model.to(self.device).eval()

    @torch.no_grad()
    def decode(
        self,
        representation: Union[torch.Tensor, np.ndarray],
        return_logits: bool = False,
    ) -> Union[str, List[str], Dict]:
        """
        Decode encoder hidden states into a transcription.

        Args:
            representation: Encoder output — shape (1, 1500, d_model) or (1500, d_model).
                Accepts both torch tensors and numpy arrays.
            return_logits: If True, also return the per-token logits obtained by a
                teacher-forcing forward pass over the generated sequence.

        Returns:
            str (or List[str] for a batch) when return_logits is False.
            Dict with keys when return_logits is True:
              - "text": str or List[str] — decoded transcription.
              - "logits": tensor (batch, seq_len, vocab_size) — per-token logits.
              - "token_ids": tensor (batch, seq_len+1) — full generated token sequence.
        """
        if isinstance(representation, np.ndarray):
            representation = torch.from_numpy(representation).float()
        if representation.ndim == 2:
            representation = representation.unsqueeze(0)

        encoder_outputs = BaseModelOutput(last_hidden_state=representation.to(self.device))

        # Build forced decoder prompt (language + transcribe task)
        forced_ids = None
        if self.language is not None:
            try:
                forced_ids = self.processor.get_decoder_prompt_ids(
                    language=self.language, task="transcribe"
                )
            except Exception:
                pass

        generated_ids = self.model.generate(
            encoder_outputs=encoder_outputs,
            forced_decoder_ids=forced_ids,
            max_new_tokens=448,
        )
        texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
        text: Union[str, List[str]] = texts[0] if len(texts) == 1 else texts

        if not return_logits:
            return text

        # Teacher-forcing pass: feed generated tokens back through the decoder to
        # collect logits at every position simultaneously (one forward pass).
        # decoder_input_ids = all tokens except the last (right-shifted inputs).
        decoder_input_ids = generated_ids[:, :-1]
        fwd_out = self.model(
            encoder_outputs=encoder_outputs,
            decoder_input_ids=decoder_input_ids,
        )
        return {
            "text": text,
            "logits": fwd_out.logits.cpu(),    # (batch, seq_len, vocab_size)
            "token_ids": generated_ids.cpu(),  # (batch, seq_len + 1)
        }

    def to(self, device: torch.device) -> "ATCWhisperDecoder":
        """Move the model to the specified device."""
        self.device = device
        self.model.to(device)
        return self


class ATCWhisperTranscriptor:
    """
    End-to-end ATC ASR: encodes audio with Whisper then decodes to text / logits.

    When backend="huggingface", the encoder and decoder share a single loaded model.
    When backend="faster-whisper", the encoder uses CTranslate2 and the decoder
    loads its own HuggingFace model (two separate models in memory).

    Args:
        model_id: HuggingFace model ID (e.g. "openai/whisper-small").
        device: Torch device. Auto-detects CUDA if None.
        backend: Encoder backend — "faster-whisper" (default) or "huggingface".
        language: Target language for the decoder ("en", "fr", …). None = auto-detect.
        output_hidden_states: Whether to return per-layer encoder hidden states
            (HuggingFace backend only).
        models_root: Directory for persisting downloaded model files.
    """

    def __init__(
        self,
        model_id: str = "openai/whisper-large-v3",
        device: Optional[torch.device] = None,
        backend: Literal["faster-whisper", "huggingface"] = "faster-whisper",
        language: Optional[str] = "en",
        output_hidden_states: bool = False,
        models_root: Optional[Union[str, Path]] = None,
    ) -> None:
        self.encoder = ATCWhisperEncoder(
            model_id=model_id,
            device=device,
            backend=backend,
            output_hidden_states=output_hidden_states,
            models_root=models_root,
        )
        # Share the HuggingFace model when available to avoid loading it twice.
        shared_model = self.encoder.model if backend == "huggingface" else None
        shared_processor = self.encoder.processor if backend == "huggingface" else None

        self.decoder = ATCWhisperDecoder(
            model_id=model_id,
            device=device,
            language=language,
            model=shared_model,
            processor=shared_processor,
            models_root=models_root,
        )

    def forward_encoder(
        self,
        audio_path: Optional[str] = None,
        audio_array: Optional[np.ndarray] = None,
        sampling_rate: Optional[int] = None,
        return_hidden_states: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode audio and return encoder hidden states."""
        return self.encoder.encode(
            audio_path=audio_path,
            audio_array=audio_array,
            sampling_rate=sampling_rate,
            return_hidden_states=return_hidden_states,
        )

    def forward_decoder(
        self,
        representation: Union[torch.Tensor, np.ndarray],
        return_logits: bool = False,
    ) -> Union[str, List[str], Dict]:
        """Decode encoder hidden states into a transcription (and optionally logits)."""
        return self.decoder.decode(representation=representation, return_logits=return_logits)

    def forward(
        self,
        audio_path: Optional[str] = None,
        audio_array: Optional[np.ndarray] = None,
        sampling_rate: Optional[int] = None,
        return_representation: bool = False,
        return_logits: bool = False,
        return_hidden_states: Optional[bool] = None,
    ) -> Union[str, Dict]:
        """
        Full encode → decode pipeline.

        Args:
            audio_path: Path to an audio file.
            audio_array: Raw audio samples as a numpy array.
            sampling_rate: Sample rate of audio_array.
            return_representation: Include encoder hidden states in the output dict.
            return_logits: Include decoder token logits in the output dict.
            return_hidden_states: Include per-layer encoder hidden states
                (HuggingFace backend only).

        Returns:
            str when neither return_representation nor return_logits is True.
            Otherwise a Dict with keys: "text", and optionally "representation",
            "hidden_states", "logits", "token_ids".
        """
        enc_out = self.forward_encoder(
            audio_path=audio_path,
            audio_array=audio_array,
            sampling_rate=sampling_rate,
            return_hidden_states=return_hidden_states,
        )
        dec_out = self.forward_decoder(
            representation=enc_out["representation"],
            return_logits=return_logits,
        )

        if not return_representation and not return_logits:
            return dec_out  # plain str

        result: Dict = dec_out if isinstance(dec_out, dict) else {"text": dec_out}

        if return_representation:
            result["representation"] = enc_out["representation"]
        if "hidden_states" in enc_out:
            result["hidden_states"] = enc_out["hidden_states"]

        return result


if __name__ == "__main__":
    import torch as _torch
    _device = _torch.device("cuda:0" if _torch.cuda.is_available() else "cpu")
    print(f"Device: {_device}" + (f" ({_torch.cuda.get_device_name(0)})" if _device.type == "cuda" else ""))

    # Example 1: full pipeline with faster-whisper encoder
    print("Initialising ATCWhisperTranscriptor (faster-whisper backend)…")
    transcriptor = ATCWhisperTranscriptor(
        model_id="openai/whisper-large-v3",
        device=_device,
        backend="faster-whisper",
        language="en",
    )

    dummy_audio = np.zeros(16_000 * 3, dtype=np.float32)  # 3 s of silence at 16 kHz

    text = transcriptor.forward(audio_array=dummy_audio, sampling_rate=16_000)
    print("Transcription:", text)

    result = transcriptor.forward(
        audio_array=dummy_audio,
        sampling_rate=16_000,
        return_representation=True,
        return_logits=True,
    )
    print("Representation shape:", result["representation"].shape)  # (1, 1500, d_model)
    print("Logits shape:        ", result["logits"].shape)          # (1, seq_len, vocab_size)
    print("Token IDs shape:     ", result["token_ids"].shape)

    # Example 2: encoder and decoder used separately
    print("\nEncoder / decoder used separately…")
    encoder = ATCWhisperEncoder(model_id="openai/whisper-large-v3", backend="faster-whisper")
    enc_out = encoder.encode(audio_array=dummy_audio, sampling_rate=16_000)
    print("Encoder output shape:", enc_out["representation"].shape)

    decoder = ATCWhisperDecoder(model_id="openai/whisper-large-v3", language="en")
    decoded = decoder.decode(enc_out["representation"], return_logits=True)
    print("Decoded text:        ", decoded["text"])
    print("Logits shape:        ", decoded["logits"].shape)
