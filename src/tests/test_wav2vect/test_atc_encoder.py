"""
Unit tests for ATCEncoder.
Focus on output shapes and data types — the underlying model is pretrained,
so we do not test accuracy, only that the API contract is respected.
"""

import numpy as np
import pytest
import torch

from joint_embedding_voice2traj.model.wav2vect import ATCEncoder

# Wav2Vec2-XLS-R-300M hidden dimension
HIDDEN_DIM = 1024

# 1 second of silence at 16 kHz — cheap to process
DUMMY_AUDIO = np.zeros(16_000, dtype=np.float32)
DUMMY_SR = 16_000


@pytest.fixture(scope="module")
def encoder():
    """Shared encoder instance — loaded once per module to save time."""
    return ATCEncoder(output_hidden_states=False)


@pytest.fixture(scope="module")
def encoder_with_hs():
    """Encoder with hidden states enabled — loaded once per module."""
    return ATCEncoder(output_hidden_states=True)


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def test_encoder_initialization(encoder):
    """Encoder loads without error and exposes expected attributes."""
    print("=" * 60)
    print("Testing ATCEncoder - Initialisation")
    print("=" * 60)

    assert encoder.target_sampling_rate == DUMMY_SR
    assert encoder.model is not None
    assert encoder.processor is not None
    print(">>> Encoder initialised OK")
    print()


# ---------------------------------------------------------------------------
# Output shape — representation
# ---------------------------------------------------------------------------

def test_encode_returns_representation_key(encoder):
    """encode() must return a dict containing the 'representation' key."""
    output = encoder.encode(audio_array=DUMMY_AUDIO, sampling_rate=DUMMY_SR)
    assert "representation" in output


def test_encode_representation_shape(encoder):
    """Encoder representation must have shape (1, T, HIDDEN_DIM)."""
    print("=" * 60)
    print("Testing ATCEncoder - Representation Shape")
    print("=" * 60)

    output = encoder.encode(audio_array=DUMMY_AUDIO, sampling_rate=DUMMY_SR)
    rep = output["representation"]

    assert isinstance(rep, torch.Tensor)
    assert rep.ndim == 3, f"Expected 3-D tensor, got {rep.ndim}-D"
    assert rep.shape[0] == 1,       f"Batch dimension must be 1, got {rep.shape[0]}"
    assert rep.shape[2] == HIDDEN_DIM, f"Hidden dim must be {HIDDEN_DIM}, got {rep.shape[2]}"
    assert rep.shape[1] > 0,        "Time dimension must be positive"

    print(f">>> Representation shape: {rep.shape}")
    print()


def test_encode_representation_is_finite(encoder):
    """Representation values must all be finite (no NaN/Inf)."""
    output = encoder.encode(audio_array=DUMMY_AUDIO, sampling_rate=DUMMY_SR)
    assert torch.isfinite(output["representation"]).all()


def test_encode_representation_on_cpu(encoder):
    """Representation tensor must be on CPU after encode()."""
    output = encoder.encode(audio_array=DUMMY_AUDIO, sampling_rate=DUMMY_SR)
    assert output["representation"].device.type == "cpu"


# ---------------------------------------------------------------------------
# Hidden states
# ---------------------------------------------------------------------------

def test_encode_hidden_states_not_returned_by_default(encoder):
    """Hidden states must NOT be in the output when not requested."""
    output = encoder.encode(audio_array=DUMMY_AUDIO, sampling_rate=DUMMY_SR,
                            return_hidden_states=False)
    assert "hidden_states" not in output


def test_encode_hidden_states_returned_when_requested(encoder_with_hs):
    """Hidden states must be present when return_hidden_states=True."""
    print("=" * 60)
    print("Testing ATCEncoder - Hidden States")
    print("=" * 60)

    output = encoder_with_hs.encode(audio_array=DUMMY_AUDIO, sampling_rate=DUMMY_SR)

    assert "hidden_states" in output
    hidden = output["hidden_states"]
    assert isinstance(hidden, tuple)
    assert len(hidden) > 0

    # Each hidden state must have shape (1, T, HIDDEN_DIM)
    for hs in hidden:
        assert hs.ndim == 3
        assert hs.shape[2] == HIDDEN_DIM

    print(f">>> Number of hidden layers: {len(hidden)}")
    print(f">>> Each hidden state shape: {hidden[0].shape}")
    print()


def test_encode_hidden_states_override(encoder):
    """return_hidden_states argument must override the instance-level flag."""
    output = encoder.encode(audio_array=DUMMY_AUDIO, sampling_rate=DUMMY_SR,
                            return_hidden_states=True)
    assert "hidden_states" in output


# ---------------------------------------------------------------------------
# Longer audio — time dimension scales
# ---------------------------------------------------------------------------

def test_encode_longer_audio_produces_more_frames(encoder):
    """A longer audio clip must produce more time steps."""
    short = np.zeros(16_000, dtype=np.float32)   # 1 s
    long  = np.zeros(48_000, dtype=np.float32)   # 3 s

    t_short = encoder.encode(audio_array=short, sampling_rate=DUMMY_SR)["representation"].shape[1]
    t_long  = encoder.encode(audio_array=long,  sampling_rate=DUMMY_SR)["representation"].shape[1]

    assert t_long > t_short, (
        f"Longer audio should produce more frames: short={t_short}, long={t_long}"
    )
    print(f">>> 1 s -> {t_short} frames  |  3 s -> {t_long} frames")


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_encode_raises_without_audio(encoder):
    """encode() must raise ValueError when no audio source is given."""
    with pytest.raises(ValueError):
        encoder.encode()


def test_encode_raises_without_sampling_rate(encoder):
    """encode() must raise ValueError when array is given without sampling_rate."""
    with pytest.raises(ValueError):
        encoder.encode(audio_array=DUMMY_AUDIO)


# ---------------------------------------------------------------------------
# .to() device move
# ---------------------------------------------------------------------------

def test_encoder_to_returns_self(encoder):
    """ATCEncoder.to() must return the encoder instance."""
    device = torch.device("cpu")
    result = encoder.to(device)
    assert result is encoder


if __name__ == "__main__":
    test_encoder_initialization(encoder())
    test_encode_returns_representation_key(encoder())
    test_encode_representation_shape(encoder())
    test_encode_representation_is_finite(encoder())
    test_encode_representation_on_cpu(encoder())
    test_encode_hidden_states_not_returned_by_default(encoder())
    test_encode_hidden_states_returned_when_requested(encoder_with_hs())
    test_encode_hidden_states_override(encoder())
    test_encode_longer_audio_produces_more_frames(encoder())
    test_encode_raises_without_audio(encoder())
    test_encode_raises_without_sampling_rate(encoder())
    test_encoder_to_returns_self(encoder())
    print("All ATCEncoder tests passed!")
