"""
Unit tests for ATCTranscriptor.
Validates that the combined encoder-decoder pipeline respects its API contract.
Shape and type checks only — no accuracy assertions on the pretrained model.
"""

import numpy as np
import pytest
import torch

from joint_embedding_voice2traj.model.wav2vect import ATCTranscriptor

HIDDEN_DIM = 1024

# 1 second of silence at 16 kHz
DUMMY_AUDIO = np.zeros(16_000, dtype=np.float32)
DUMMY_SR = 16_000


@pytest.fixture(scope="module")
def transcriptor():
    """Shared transcriptor instance — loaded once per module to save time."""
    return ATCTranscriptor(use_lm=False, output_hidden_states=False)


@pytest.fixture(scope="module")
def transcriptor_with_hs():
    """Transcriptor with hidden states enabled — loaded once per module."""
    return ATCTranscriptor(use_lm=False, output_hidden_states=True)


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def test_transcriptor_initialization(transcriptor):
    """ATCTranscriptor must expose a working encoder and decoder."""
    print("=" * 60)
    print("Testing ATCTranscriptor - Initialisation")
    print("=" * 60)

    assert transcriptor.encoder is not None
    assert transcriptor.decoder is not None
    # The decoder must reuse the same model instance as the encoder
    assert transcriptor.decoder.model is transcriptor.encoder.model
    print(">>> Transcriptor initialised OK")
    print(">>> Encoder and decoder share the same model: OK")
    print()


# ---------------------------------------------------------------------------
# forward_encoder
# ---------------------------------------------------------------------------

def test_forward_encoder_output_shape(transcriptor):
    """forward_encoder() must return a dict with a correctly shaped representation."""
    print("=" * 60)
    print("Testing ATCTranscriptor - forward_encoder Shape")
    print("=" * 60)

    output = transcriptor.forward_encoder(
        audio_array=DUMMY_AUDIO, sampling_rate=DUMMY_SR
    )
    assert "representation" in output

    rep = output["representation"]
    assert rep.ndim == 3
    assert rep.shape[0] == 1
    assert rep.shape[2] == HIDDEN_DIM

    print(f">>> Representation shape: {rep.shape}")
    print()


# ---------------------------------------------------------------------------
# forward_decoder
# ---------------------------------------------------------------------------

def test_forward_decoder_returns_string(transcriptor):
    """forward_decoder() must return a str given a valid representation."""
    print("=" * 60)
    print("Testing ATCTranscriptor - forward_decoder Output Type")
    print("=" * 60)

    rep = torch.randn(1, 50, HIDDEN_DIM)
    result = transcriptor.forward_decoder(rep)
    assert isinstance(result, str)
    print(f">>> Decoded: '{result}'")
    print()


# ---------------------------------------------------------------------------
# forward — text-only mode
# ---------------------------------------------------------------------------

def test_forward_returns_string_by_default(transcriptor):
    """forward() must return a plain str when return_representation=False."""
    print("=" * 60)
    print("Testing ATCTranscriptor - forward Text-Only")
    print("=" * 60)

    result = transcriptor.forward(
        audio_array=DUMMY_AUDIO, sampling_rate=DUMMY_SR
    )
    assert isinstance(result, str)
    print(f">>> Transcription (dummy): '{result}'")
    print()


# ---------------------------------------------------------------------------
# forward — with representation
# ---------------------------------------------------------------------------

def test_forward_with_representation_returns_dict(transcriptor):
    """forward(return_representation=True) must return a dict with 'text' and 'representation'."""
    print("=" * 60)
    print("Testing ATCTranscriptor - forward With Representation")
    print("=" * 60)

    result = transcriptor.forward(
        audio_array=DUMMY_AUDIO,
        sampling_rate=DUMMY_SR,
        return_representation=True,
    )
    assert isinstance(result, dict)
    assert "text" in result
    assert "representation" in result
    assert isinstance(result["text"], str)
    assert isinstance(result["representation"], torch.Tensor)
    assert result["representation"].ndim == 3
    assert result["representation"].shape[2] == HIDDEN_DIM

    print(f">>> text: '{result['text']}'")
    print(f">>> representation shape: {result['representation'].shape}")
    print()


# ---------------------------------------------------------------------------
# forward — with hidden states
# ---------------------------------------------------------------------------

def test_forward_with_hidden_states_includes_them(transcriptor_with_hs):
    """forward(return_hidden_states=True, return_representation=True) must include 'hidden_states'."""
    result = transcriptor_with_hs.forward(
        audio_array=DUMMY_AUDIO,
        sampling_rate=DUMMY_SR,
        return_representation=True,
        return_hidden_states=True,
    )
    assert "hidden_states" in result
    assert isinstance(result["hidden_states"], tuple)
    assert len(result["hidden_states"]) > 0
    print(f">>> Number of hidden layers returned: {len(result['hidden_states'])}")


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_forward_raises_without_audio(transcriptor):
    """forward() must raise ValueError when no audio source is given."""
    with pytest.raises(ValueError):
        transcriptor.forward()


if __name__ == "__main__":
    test_transcriptor_initialization(transcriptor())
    test_forward_decoder_returns_string(transcriptor())
    test_forward_encoder_output_shape(transcriptor())
    test_forward_returns_string_by_default(transcriptor())
    test_forward_with_representation_returns_dict(transcriptor())
    test_forward_with_hidden_states_includes_them(transcriptor_with_hs())
    test_forward_raises_without_audio(transcriptor())
    print("All ATCTranscriptor tests passed!")