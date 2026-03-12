"""
Unit tests for xLSTM model.
Tests model construction, output shape, invalid config, and gradient flow.
"""

import pytest
import torch

from joint_embedding_voice2traj.model.x_lstm import xLSTM


def test_xlstm_model_creation_and_forward():
    """Test xLSTM model creation and forward output shape."""
    print("=" * 60)
    print("Testing xLSTM - Creation and Forward")
    print("=" * 60)

    batch = 8
    seq_len = 11
    input_size = 6
    hidden_size = 32
    prediction_steps = 2

    model = xLSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_blocks=4,
        block_types=['s', 'm', 's', 'm'],
        num_heads=4,
        head_dim=8,
        prediction_steps=prediction_steps,
    )

    x = torch.randn(batch, seq_len, input_size)
    pred = model(x)

    assert pred.shape == (batch, prediction_steps, input_size)
    assert torch.isfinite(pred).all()

    print(f">>> Input shape: {x.shape}")
    print(f">>> Prediction shape: {pred.shape}")
    print()


def test_xlstm_model_invalid_blocks_length():
    """Test that block_types length must match num_blocks."""
    print("Testing xLSTM - Invalid block_types length")
    print("=" * 60)

    with pytest.raises(AssertionError):
        xLSTM(
            input_size=6,
            hidden_size=32,
            num_blocks=3,
            block_types=['s', 'm'],
            prediction_steps=1,
        )

    print(">>> Invalid block_types length correctly rejected")
    print()


def test_xlstm_model_gradient_flow():
    """Test gradient flow through full xLSTM model."""
    print("Testing xLSTM - Gradient Flow")
    print("=" * 60)

    torch.manual_seed(0)
    model = xLSTM(
        input_size=6,
        hidden_size=24,
        num_blocks=2,
        block_types=['s', 'm'],
        num_heads=3,
        head_dim=8,
        prediction_steps=1,
    )

    x = torch.randn(4, 11, 6, requires_grad=True)
    pred = model(x)
    loss = pred.pow(2).mean()
    loss.backward()

    assert x.grad is not None
    assert x.grad.abs().sum() > 0
    for param in model.parameters():
        if param.requires_grad:
            assert param.grad is not None

    print(">>> Backward pass OK")
    print()


if __name__ == "__main__":
    test_xlstm_model_creation_and_forward()
    test_xlstm_model_invalid_blocks_length()
    test_xlstm_model_gradient_flow()
    print("All xLSTM model tests passed!")
