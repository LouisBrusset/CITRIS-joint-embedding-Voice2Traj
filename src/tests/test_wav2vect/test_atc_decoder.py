"""
Unit tests for ATCDecoder.
Focus on output types and shapes — the underlying model is pretrained,
so we only validate that the API contract is respected.
"""

import numpy as np
import pytest
import torch

from joint_embedding_voice2traj.model.wav2vect import ATCDecoder

# Wav2Vec2-XLS-R-300M hidden dimension
HIDDEN_DIM = 1024

# Fake encoder representations (batch=1 or batch=2, T=50 frames)
SINGLE_REP = torch.randn(1, 50, HIDDEN_DIM)
BATCH_REP  = torch.randn(2, 50, HIDDEN_DIM)
UNBATCHED_REP = torch.randn(50, HIDDEN_DIM)  # no batch dimension


@pytest.fixture(scope="module")
def decoder():
    """Shared decoder instance — loaded once per module to save time."""
    return ATCDecoder(use_lm=False)


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def test_decoder_initialization(decoder):
    """Decoder loads without error and exposes expected attributes."""
    print("=" * 60)
    print("Testing ATCDecoder - Initialisation")
    print("=" * 60)

    assert decoder.model is not None
    assert decoder.processor is not None
    assert not decoder.use_lm
    print(">>> Decoder initialised OK")
    print()


# ---------------------------------------------------------------------------
# Single sample decoding
# ---------------------------------------------------------------------------

def test_decode_single_returns_string(decoder):
    """decode() must return a plain str for a single-sample tensor."""
    print("=" * 60)
    print("Testing ATCDecoder - Single Sample Output Type")
    print("=" * 60)

    result = decoder.decode(SINGLE_REP)
    assert isinstance(result, str), f"Expected str, got {type(result)}"
    print(f">>> Decoded (single): '{result}'")
    print()


def test_decode_unbatched_tensor_returns_string(decoder):
    """A 2-D (unbatched) tensor must still return a plain str."""
    result = decoder.decode(UNBATCHED_REP)
    assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Batch decoding
# ---------------------------------------------------------------------------

def test_decode_batch_returns_list(decoder):
    """decode() must return a list of str for a batched tensor."""
    print("=" * 60)
    print("Testing ATCDecoder - Batch Output Type")
    print("=" * 60)

    result = decoder.decode(BATCH_REP)
    assert isinstance(result, list), f"Expected list, got {type(result)}"
    assert len(result) == 2, f"Expected 2 items, got {len(result)}"
    for item in result:
        assert isinstance(item, str)
    print(f">>> Decoded (batch): {result}")
    print()


# ---------------------------------------------------------------------------
# numpy input
# ---------------------------------------------------------------------------

def test_decode_accepts_numpy_array(decoder):
    """decode() must accept np.ndarray in addition to torch.Tensor."""
    np_rep = SINGLE_REP.numpy()
    result = decoder.decode(np_rep)
    assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Output is always a string (no empty crash)
# ---------------------------------------------------------------------------

def test_decode_does_not_crash_on_zero_rep(decoder):
    """Decoding an all-zero representation must not raise an exception."""
    zero_rep = torch.zeros(1, 50, HIDDEN_DIM)
    result = decoder.decode(zero_rep)
    assert isinstance(result, str)


if __name__ == "__main__":
    test_decoder_initialization(decoder())
    test_decode_single_returns_string(decoder())
    test_decode_unbatched_tensor_returns_string(decoder())
    test_decode_batch_returns_list(decoder())
    test_decode_accepts_numpy_array(decoder())
    test_decode_does_not_crash_on_zero_rep(decoder())
    print("All ATCDecoder tests passed!")