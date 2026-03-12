"""
Unit tests for LSTMPredictor.
Covers model construction, forward pass, truncated BPTT path, and gradients.
"""

import pytest
import torch

from joint_embedding_voice2traj.model.lstm_normal import LSTMPredictor


def test_lstm_predictor_forward_concat_batch_first():
    """Test standard forward pass with batch_first=True and concat branch combine."""
    print("=" * 60)
    print("Testing LSTMPredictor - Forward (concat, batch_first=True)")
    print("=" * 60)

    model = LSTMPredictor(
        input_size=6,
        hidden_size=16,
        output_size=6,
        prediction_horizon=3,
        num_series_layers=2,
        num_parallel=2,
        parallel_combine="concat",
        dropout=0.1,
        batch_first=True,
    )

    x = torch.randn(5, 11, 6)
    pred, hidden = model(x)

    assert pred.shape == (5, 3, 6)
    assert len(hidden) == 2
    assert hidden[0][0].shape == (2, 5, 16)
    assert torch.isfinite(pred).all()

    print(f">>> Input shape: {x.shape}")
    print(f">>> Prediction shape: {pred.shape}")
    print()


def test_lstm_predictor_forward_non_batch_first():
    """Test forward pass with batch_first=False."""
    print("Testing LSTMPredictor - Forward (batch_first=False)")
    print("=" * 60)

    model = LSTMPredictor(
        input_size=4,
        hidden_size=12,
        output_size=2,
        prediction_horizon=5,
        num_series_layers=1,
        num_parallel=1,
        parallel_combine="mean",
        batch_first=False,
    )

    x = torch.randn(9, 3, 4)  # (seq, batch, features)
    pred, _ = model(x)

    assert pred.shape == (5, 3, 2)
    assert torch.isfinite(pred).all()


def test_lstm_predictor_truncated_bptt_path():
    """Test chunked forward pass with truncate_length."""
    print("Testing LSTMPredictor - Truncated BPTT")
    print("=" * 60)

    model = LSTMPredictor(
        input_size=3,
        hidden_size=10,
        output_size=2,
        prediction_horizon=2,
        num_series_layers=1,
        num_parallel=3,
        parallel_combine="sum",
        batch_first=True,
    )

    x = torch.randn(4, 17, 3)
    pred, hidden = model(x, hidden=None, truncate_length=6)

    assert pred.shape == (4, 2, 2)
    assert len(hidden) == 3
    for h_n, c_n in hidden:
        assert h_n.shape == (1, 4, 10)
        assert c_n.shape == (1, 4, 10)
    assert torch.isfinite(pred).all()


def test_lstm_predictor_invalid_parallel_combine():
    """Test invalid parallel_combine argument."""
    with pytest.raises(ValueError):
        LSTMPredictor(
            input_size=2,
            hidden_size=8,
            output_size=1,
            prediction_horizon=1,
            parallel_combine="invalid",
        )


def test_lstm_predictor_gradient_flow():
    """Test backward pass and gradient flow through trainable parameters."""
    print("Testing LSTMPredictor - Gradient Flow")
    print("=" * 60)

    torch.manual_seed(0)
    model = LSTMPredictor(
        input_size=6,
        hidden_size=14,
        output_size=6,
        prediction_horizon=1,
        num_series_layers=1,
        num_parallel=2,
        parallel_combine="concat",
        batch_first=True,
    )

    x = torch.randn(4, 12, 6, requires_grad=True)
    pred, _ = model(x)
    loss = pred.pow(2).mean()
    loss.backward()

    assert x.grad is not None
    assert x.grad.abs().sum() > 0

    for param in model.parameters():
        if param.requires_grad:
            assert param.grad is not None


if __name__ == "__main__":
    test_lstm_predictor_forward_concat_batch_first()
    test_lstm_predictor_forward_non_batch_first()
    test_lstm_predictor_truncated_bptt_path()
    test_lstm_predictor_invalid_parallel_combine()
    test_lstm_predictor_gradient_flow()
    print("All LSTMPredictor tests passed!")
