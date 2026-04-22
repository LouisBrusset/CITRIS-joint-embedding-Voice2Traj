"""
Classes for encoding ATC speech and decoding transcriptions using the ATC-finetuned Wav2Vec2-XLS-R model.

Based on the model: Jzuluaga/wav2vec2-xls-r-300m-en-atc-uwb-atcc-and-atcosim
Paper: https://arxiv.org/abs/2203.16822
Author: Juan Zuluaga-Gomez et al.
"""

import os
import json
from pathlib import Path
from typing import Union, Optional, Dict, List

import numpy as np
import torch
import torchaudio
from transformers import AutoModelForCTC, Wav2Vec2Processor, Wav2Vec2ProcessorWithLM


def _project_root() -> Path:
    """Returns the repository root path."""
    return Path(__file__).resolve().parents[3]


def _local_model_dir(model_id: str, models_root: Optional[Union[str, Path]] = None) -> Path:
    """Builds the local directory used to persist pretrained assets."""
    root = Path(models_root) if models_root is not None else _project_root() / "models"
    model_name = model_id.split("/")[-1]
    return root / model_name


def _from_pretrained_with_optional_token(loader_cls, source: str, **kwargs):
    """Loads a Hugging Face artifact and uses HF_TOKEN when available."""
    hf_token = _resolve_hf_token()
    if hf_token:
        try:
            return loader_cls.from_pretrained(source, token=hf_token, **kwargs)
        except TypeError:
            return loader_cls.from_pretrained(source, use_auth_token=hf_token, **kwargs)
    return loader_cls.from_pretrained(source, **kwargs)


def _resolve_hf_token() -> Optional[str]:
    """Resolves Hugging Face token from environment, then local JSON files."""
    env_token = os.getenv("HF_TOKEN")
    if env_token:
        return env_token

    candidate_files = [
        _project_root() / "huggingface_token.json",
        Path(__file__).resolve().parent / "huggingface_token.json",
    ]

    for token_file in candidate_files:
        if not token_file.exists():
            continue

        try:
            with open(token_file, "r", encoding="utf-8") as file_obj:
                data = json.load(file_obj)
        except (OSError, json.JSONDecodeError):
            continue

        if isinstance(data, str) and data.strip():
            return data.strip()

        if isinstance(data, dict):
            for key in ("HF_TOKEN", "hf_token", "token", "huggingface_token"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

    return None


def _load_audio_file(audio_path: str) -> tuple:
    """Load an audio file as (waveform_tensor, sample_rate).

    Tries torchaudio.load first. If that fails (no installed backend),
    falls back to ffmpeg + Python stdlib wave module. ffmpeg must be on PATH.
    """
    try:
        return torchaudio.load(audio_path)
    except RuntimeError:
        return _load_with_ffmpeg(audio_path)


def _load_with_ffmpeg(audio_path: str) -> tuple:
    """Decode audio with ffmpeg as subprocess, read result with stdlib wave."""
    import shutil
    import subprocess
    import tempfile
    import wave as _wave

    ffmpeg_cmd = shutil.which("ffmpeg")
    if not ffmpeg_cmd:
        raise RuntimeError(
            f"torchaudio found no backend to decode '{audio_path}'. "
            "Install ffmpeg and add it to PATH, or install a torchaudio audio backend."
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        subprocess.run(
            [ffmpeg_cmd, "-y", "-i", audio_path, "-f", "wav", tmp_path],
            check=True,
            capture_output=True,
        )
        with _wave.open(tmp_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    dtype_map = {1: np.int8, 2: np.int16, 4: np.int32}
    dtype = dtype_map.get(sampwidth, np.int16)
    data = np.frombuffer(raw, dtype=dtype).astype(np.float32) / float(np.iinfo(dtype).max)
    if n_channels > 1:
        waveform = torch.from_numpy(data.reshape(-1, n_channels).T)  # (channels, samples)
    else:
        waveform = torch.from_numpy(data[np.newaxis, :])
    return waveform, framerate


def pad_or_truncate(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """Pad with zeros or truncate to exactly target_samples."""
    if len(audio) >= target_samples:
        return audio[:target_samples]
    return np.pad(audio, (0, target_samples - len(audio)))


class ATCEncoder:
    """
    Encodes ATC speech audio into vector representations using the ATC-finetuned Wav2Vec2-XLS-R model.

    This class loads the model and processor, handles audio preprocessing, and returns the encoder representation.
    """
    def __init__(
            self,
            model_id: str = "Jzuluaga/wav2vec2-xls-r-300m-en-atc-uwb-atcc-and-atcosim",
            device: Optional[torch.device] = None,
            output_hidden_states: bool = False,
            models_root: Optional[Union[str, Path]] = None,
        ) -> None:
        """
        Initializes the encoder.

        Args:
            model_id (str): Hugging Face model identifier.
            device (torch.device, optional): Device to run the model on. If None, auto-detects CUDA.
            output_hidden_states (bool): If True, the forward pass also returns hidden states.
        """
        self.model_id = model_id
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_hidden_states = output_hidden_states
        self.local_model_path = _local_model_dir(model_id=model_id, models_root=models_root)

        # Try local first; if missing/incomplete, download once and persist locally.
        if self.local_model_path.exists():
            try:
                self.processor = Wav2Vec2Processor.from_pretrained(
                    str(self.local_model_path),
                    local_files_only=True,
                )
                self.model = AutoModelForCTC.from_pretrained(
                    str(self.local_model_path),
                    local_files_only=True,
                )
            except (OSError, ValueError):
                self.processor = _from_pretrained_with_optional_token(Wav2Vec2Processor, model_id)
                self.model = _from_pretrained_with_optional_token(AutoModelForCTC, model_id)
                self.local_model_path.mkdir(parents=True, exist_ok=True)
                self.processor.save_pretrained(str(self.local_model_path))
                self.model.save_pretrained(str(self.local_model_path))
        else:
            self.processor = _from_pretrained_with_optional_token(Wav2Vec2Processor, model_id)
            self.model = _from_pretrained_with_optional_token(AutoModelForCTC, model_id)
            self.local_model_path.mkdir(parents=True, exist_ok=True)
            self.processor.save_pretrained(str(self.local_model_path))
            self.model.save_pretrained(str(self.local_model_path))

        self.model.to(self.device)
        self.model.eval()

        # Store the target sampling rate expected by the model (usually 16kHz)
        self.target_sampling_rate = self.processor.feature_extractor.sampling_rate

    def _load_and_resample(
            self, 
            audio_path: Optional[str] = None, 
            audio_array: Optional[np.ndarray] = None, 
            sampling_rate: Optional[int] = None,
        ) -> np.ndarray:
        """
        Internal method to load and resample audio to the target rate.

        Args:
            audio_path (str, optional): Path to an audio file.
            audio_array (np.ndarray, optional): Raw audio array.
            sampling_rate (int, optional): Sampling rate of the provided array.

        Returns:
            np.ndarray: Resampled audio array at the target rate.

        Raises:
            ValueError: If neither audio_path nor audio_array is provided.
        """
        if audio_path is not None:
            # Load audio (torchaudio if backend available, else ffmpeg fallback)
            waveform, orig_sr = _load_audio_file(audio_path)
            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            audio = waveform.squeeze().numpy()
            current_sr = orig_sr
        elif audio_array is not None:
            audio = audio_array
            if sampling_rate is None:
                raise ValueError("sampling_rate must be provided when using audio_array.")
            current_sr = sampling_rate
        else:
            raise ValueError("Either audio_path or audio_array must be provided.")

        # Resample if necessary
        if current_sr != self.target_sampling_rate:
            resampler = torchaudio.transforms.Resample(current_sr, self.target_sampling_rate)
            audio_tensor = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
            resampled = resampler(audio_tensor).squeeze().numpy()
        else:
            resampled = audio

        return resampled

    @torch.no_grad()
    def encode(
        self,
        audio_path: Optional[str] = None,
        audio_array: Optional[np.ndarray] = None,
        sampling_rate: Optional[int] = None,
        return_hidden_states: Optional[bool] = None,
        pad_to_duration_s: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Encodes the input audio into a vector representation.

        Args:
            audio_path (str, optional): Path to an audio file.
            audio_array (np.ndarray, optional): Raw audio array.
            sampling_rate (int, optional): Sampling rate of the array.
            return_hidden_states (bool, optional): Overrides the instance setting.
            pad_to_duration_s (float, optional): If set, pad or truncate audio to this
                duration (seconds) before encoding. Produces a fixed-size representation.

        Returns:
            Dict[str, torch.Tensor]: A dictionary containing:
                - "representation": shape (1, T, 1024). T is fixed when pad_to_duration_s is set.
                - "hidden_states" (optional): If return_hidden_states=True, all hidden layers.
        """
        audio = self._load_and_resample(audio_path, audio_array, sampling_rate)

        if pad_to_duration_s is not None:
            target_samples = int(pad_to_duration_s * self.target_sampling_rate)
            audio = pad_or_truncate(audio, target_samples)

        inputs = self.processor(audio, sampling_rate=self.target_sampling_rate, return_tensors="pt")
        input_values = inputs.input_values.to(self.device)

        # Determine whether to return hidden states
        return_hs = return_hidden_states if return_hidden_states is not None else self.output_hidden_states

        # Forward through the base Wav2Vec2 encoder to get the representation
        outputs = self.model.wav2vec2(
            input_values,
            output_hidden_states=return_hs,
            return_dict=True,
        )
        representation = outputs.last_hidden_state  # Shape: (batch, time, dim)
        result = {
            "representation": representation,
        }
        if return_hs:
            result["hidden_states"] = outputs.hidden_states

        # Move tensors to CPU for further use
        for key in result:
            if isinstance(result[key], torch.Tensor):
                result[key] = result[key].cpu()
            elif isinstance(result[key], tuple):
                result[key] = tuple(t.cpu() for t in result[key])

        return result

    @torch.no_grad()
    def encode_batch(
        self,
        audio_arrays: List[np.ndarray],
        sampling_rate: int = 16_000,
        pad_to_duration_s: float = 30.0,
    ) -> torch.Tensor:
        """
        Encodes a batch of audio arrays into fixed-size representations.

        All arrays are resampled, then padded / truncated to pad_to_duration_s so
        they share the same length and can be stacked into a single tensor.

        Args:
            audio_arrays: List of float32 (or int16) mono numpy arrays.
            sampling_rate: Sampling rate of the input arrays.
            pad_to_duration_s: Target audio duration in seconds (default 30 s).

        Returns:
            torch.Tensor of shape (batch, T_fixed, 1024) on CPU.
        """
        target_samples = int(pad_to_duration_s * self.target_sampling_rate)
        padded = []
        for audio in audio_arrays:
            audio = audio.astype(np.float32)
            if sampling_rate != self.target_sampling_rate:
                resampler = torchaudio.transforms.Resample(sampling_rate, self.target_sampling_rate)
                audio = resampler(torch.from_numpy(audio).unsqueeze(0)).squeeze().numpy()
            padded.append(pad_or_truncate(audio, target_samples))

        # Use the feature_extractor directly to avoid Pylance stub limitations on
        # Wav2Vec2Processor.__call__ kwargs.
        inputs = self.processor.feature_extractor(  # type: ignore[attr-defined]
            padded,
            sampling_rate=self.target_sampling_rate,
            return_tensors="pt",
            padding=False,
        )
        input_values = inputs.input_values.to(self.device)

        outputs = self.model.wav2vec2(input_values, return_dict=True)
        return outputs.last_hidden_state.cpu()  # (batch, T_fixed, 1024)

    def to(self, device: torch.device) -> "ATCEncoder":
        """Moves the model to the specified device."""
        self.device = device
        self.model.to(device)
        return self


class ATCDecoder:
    """
    Decodes encoder representations into text transcriptions.

    Supports both greedy decoding and language model (LM) enhanced decoding
    if a KenLM model is available.
    """
    def __init__(
        self,
        model_id: str = "Jzuluaga/wav2vec2-xls-r-300m-en-atc-uwb-atcc-and-atcosim",
        use_lm: bool = False,
        device: Optional[torch.device] = None,
        model: Optional[AutoModelForCTC] = None,
        models_root: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Initializes the decoder.

        Args:
            model_id (str): Hugging Face model identifier.
            use_lm (bool): If True, use the processor with LM for decoding. Requires KenLM to be installed.
            device (torch.device, optional): Device for potential future use.
            model (AutoModelForCTC, optional): Preloaded model used to project encoder representations through lm_head before decoding.
        """
        self.model_id = model_id
        self.use_lm = use_lm
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.local_model_path = _local_model_dir(model_id=model_id, models_root=models_root)

        # Load the appropriate processor
        if use_lm:
            try:
                if self.local_model_path.exists():
                    try:
                        self.processor = Wav2Vec2ProcessorWithLM.from_pretrained(
                            str(self.local_model_path),
                            local_files_only=True,
                        )
                    except (OSError, ValueError):
                        self.processor = _from_pretrained_with_optional_token(
                            Wav2Vec2ProcessorWithLM,
                            model_id,
                        )
                        self.local_model_path.mkdir(parents=True, exist_ok=True)
                        self.processor.save_pretrained(str(self.local_model_path))
                else:
                    self.processor = _from_pretrained_with_optional_token(
                        Wav2Vec2ProcessorWithLM,
                        model_id,
                    )
                    self.local_model_path.mkdir(parents=True, exist_ok=True)
                    self.processor.save_pretrained(str(self.local_model_path))
            except ImportError as e:
                raise ImportError(
                    "LM decoding requires KenLM. Install with: pip install https://github.com/kpu/kenlm/archive/master.zip"
                ) from e
        else:
            if self.local_model_path.exists():
                try:
                    self.processor = Wav2Vec2Processor.from_pretrained(
                        str(self.local_model_path),
                        local_files_only=True,
                    )
                except (OSError, ValueError):
                    self.processor = _from_pretrained_with_optional_token(Wav2Vec2Processor, model_id)
                    self.local_model_path.mkdir(parents=True, exist_ok=True)
                    self.processor.save_pretrained(str(self.local_model_path))
            else:
                self.processor = _from_pretrained_with_optional_token(Wav2Vec2Processor, model_id)
                self.local_model_path.mkdir(parents=True, exist_ok=True)
                self.processor.save_pretrained(str(self.local_model_path))

        if model is not None:
            self.model = model
        elif self.local_model_path.exists():
            try:
                self.model = AutoModelForCTC.from_pretrained(
                    str(self.local_model_path),
                    local_files_only=True,
                )
            except (OSError, ValueError):
                self.model = _from_pretrained_with_optional_token(AutoModelForCTC, model_id)
                self.local_model_path.mkdir(parents=True, exist_ok=True)
                self.model.save_pretrained(str(self.local_model_path))
        else:
            self.model = _from_pretrained_with_optional_token(AutoModelForCTC, model_id)
            self.local_model_path.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(str(self.local_model_path))

        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def decode(
        self,
        representation: Union[torch.Tensor, np.ndarray],
    ) -> Union[str, List[str]]:
        """
        Decodes encoder representations into text.

        Args:
            representation (torch.Tensor or np.ndarray): Encoder representation. 
                Shape should be (batch, time, hidden_dim) or (time, hidden_dim).
                The decoder first applies the model's lm_head to obtain logits.

        Returns:
            str or List[str]: Decoded transcription(s). If input is batched, returns a list of strings.
        """
        if isinstance(representation, np.ndarray):
            representation = torch.as_tensor(representation, dtype=torch.float32)
        if representation.ndim == 2:
            representation = representation.unsqueeze(0)
        logits = self.model.lm_head(representation.to(self.device)).cpu()

        # Ensure logits is a numpy array (required by processor.batch_decode)
        if isinstance(logits, torch.Tensor):
            logits = logits.cpu().numpy()

        # Handle single sample (no batch dimension)
        if logits.ndim == 2:
            logits = logits[np.newaxis, :, :]

        if self.use_lm:
            # ProcessorWithLM expects logits and returns a struct with .text
            decoded = self.processor.batch_decode(logits).text
        else:
            # Greedy decoding: argmax over vocabulary
            predicted_ids = np.argmax(logits, axis=-1)
            decoded = self.processor.batch_decode(predicted_ids)

        # If input was a single sample, return a string, not a list
        if len(decoded) == 1:
            return decoded[0]
        return decoded


class ATCTranscriptor:
    """
    Combined ATC ASR transcriptor: encodes audio and decodes it to text.
    Provides explicit forwards for the encoder, decoder, and full transcription path.
    """
    def __init__(
        self,
        model_id: str = "Jzuluaga/wav2vec2-xls-r-300m-en-atc-uwb-atcc-and-atcosim",
        use_lm: bool = False,
        device: Optional[torch.device] = None,
        output_hidden_states: bool = False,
        models_root: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Initializes the transcriptor with an encoder and a decoder.

        Args:
            model_id (str): Hugging Face model identifier.
            use_lm (bool): Whether to use LM decoding.
            device (torch.device, optional): Device to run on.
            output_hidden_states (bool): Whether the encoder returns hidden states.
        """
        self.encoder = ATCEncoder(
            model_id=model_id,
            device=device,
            output_hidden_states=output_hidden_states,
            models_root=models_root,
        )
        self.decoder = ATCDecoder(
            model_id=model_id,
            use_lm=use_lm,
            device=device,
            model=self.encoder.model,
            models_root=models_root,
        )

    def forward_encoder(
        self,
        audio_path: Optional[str] = None,
        audio_array: Optional[np.ndarray] = None,
        sampling_rate: Optional[int] = None,
        return_hidden_states: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Runs the encoder forward pass.

        Args:
            audio_path (str, optional): Path to an audio file.
            audio_array (np.ndarray, optional): Raw audio array.
            sampling_rate (int, optional): Sampling rate of the array.
            return_hidden_states (bool, optional): Overrides the encoder setting.

        Returns:
            Dict[str, torch.Tensor]: Encoder outputs.
        """
        return self.encoder.encode(
            audio_path=audio_path,
            audio_array=audio_array,
            sampling_rate=sampling_rate,
            return_hidden_states=return_hidden_states,
        )

    def forward_decoder(
        self,
        representation: Union[torch.Tensor, np.ndarray],
    ) -> Union[str, List[str]]:
        """
        Runs the decoder forward pass from an encoder representation.

        Args:
            representation (torch.Tensor or np.ndarray): Encoder representation.

        Returns:
            str or List[str]: Decoded transcription(s).
        """
        return self.decoder.decode(representation=representation)

    def forward(
        self,
        audio_path: Optional[str] = None,
        audio_array: Optional[np.ndarray] = None,
        sampling_rate: Optional[int] = None,
        return_representation: bool = False,
        return_hidden_states: Optional[bool] = None,
    ) -> Union[str, Dict[str, Union[str, torch.Tensor]]]:
        """
        Runs the full transcription path.

        Args:
            audio_path (str, optional): Path to an audio file.
            audio_array (np.ndarray, optional): Raw audio array.
            sampling_rate (int, optional): Sampling rate of the array.
            return_representation (bool): If True, returns the representation in addition to the transcription.
            return_hidden_states (bool, optional): Overrides the encoder setting.

        Returns:
            str or Dict[str, Union[str, torch.Tensor]]: The transcription alone,
                or a dictionary containing the transcription and representation.
        """
        encode_output = self.forward_encoder(
            audio_path=audio_path,
            audio_array=audio_array,
            sampling_rate=sampling_rate,
            return_hidden_states=return_hidden_states,
        )

        text = self.forward_decoder(encode_output["representation"])

        if not return_representation:
            return text

        result = {
            "text": text,
            "representation": encode_output["representation"],
        }
        if "hidden_states" in encode_output:
            result["hidden_states"] = encode_output["hidden_states"]

        return result




if __name__ == "__main__":
    # Example 1: Using the transcriptor for transcription
    print("Initializing ATC Transcriptor...")
    transcriptor = ATCTranscriptor(use_lm=False, output_hidden_states=False)

    # Simulate an audio array (replace with actual file or array)
    # In practice, load an audio file:
    # text = transcriptor.forward(audio_path="your_atc_audio.wav")
    # For demonstration, we create a silent dummy audio
    dummy_audio = np.zeros(16000 * 2)  # 2 seconds of silence at 16kHz
    transcription = transcriptor.forward(audio_array=dummy_audio, sampling_rate=16000)
    transcriptor_output = transcriptor.forward(
        audio_array=dummy_audio,
        sampling_rate=16000,
        return_representation=True,
    )

    print("Transcription:", transcription)
    print("Representation shape:", transcriptor_output["representation"].shape)



    # Example 2: Using encoder and decoder separately
    encoder = ATCEncoder(output_hidden_states=True)
    encoder_output = encoder.encode(audio_array=dummy_audio, sampling_rate=16000)

    # If we want hidden states, we can access them
    if "hidden_states" in encoder_output:
        print("Number of hidden layers:", len(encoder_output["hidden_states"]))

    # Decode from the encoder representation; the decoder applies lm_head internally
    decoder = ATCDecoder(use_lm=False)
    decoded_text = decoder.decode(encoder_output["representation"])
    print("Decoder output (from separate decoder):", decoded_text)