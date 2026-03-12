"""
Unit tests for FFNN encoder.
"""

import torch

from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN


def test_ffnn_forward_shape_and_finiteness():
    """Test FFNN forward output shape and finite values."""
    print("=" * 60)
    print("Testing FFNN - Forward")
    print("=" * 60)

    model = FFNN(
        input_dim=128,
        output_dim=64,
        hidden_dims=[256, 128],
        use_batch_norm=False,
    )

    x = torch.randn(10, 128)
    out = model(x)

    assert out.shape == (10, 64)
    assert torch.isfinite(out).all()


def test_ffnn_with_batch_norm():
    """Test FFNN with batch normalization enabled."""
    model = FFNN(
        input_dim=32,
        output_dim=16,
        hidden_dims=[64],
        use_batch_norm=True,
    )

    x = torch.randn(8, 32)
    out = model(x)

    assert out.shape == (8, 16)
    assert torch.isfinite(out).all()


def test_ffnn_gradient_flow():
    """Test backward pass and gradient flow through FFNN parameters."""
    print("Testing FFNN - Gradient Flow")
    print("=" * 60)

    torch.manual_seed(0)

    model = FFNN(
        input_dim=20,
        output_dim=12,
        hidden_dims=[40, 24],
        use_batch_norm=False,
    )

    x = torch.randn(6, 20, requires_grad=True)
    out = model(x)
    loss = out.pow(2).mean()
    loss.backward()

    assert x.grad is not None
    assert x.grad.abs().sum() > 0
    for param in model.parameters():
        if param.requires_grad:
            assert param.grad is not None


if __name__ == "__main__":
    test_ffnn_forward_shape_and_finiteness()
    test_ffnn_with_batch_norm()
    test_ffnn_gradient_flow()
    print("All FFNN tests passed!")
