"""
Unit tests for BlockDiagonal.
Tests construction constraints, output shape, and gradient flow.
"""

import pytest
import torch

from joint_embedding_voice2traj.model.x_lstm import BlockDiagonal


def test_block_diagonal_creation_and_shape():
    """Test BlockDiagonal creation and forward output shape."""
    print("=" * 60)
    print("Testing BlockDiagonal - Creation and Shape")
    print("=" * 60)

    in_features = 6
    out_features = 12
    num_blocks = 3
    batch_size = 8
    seq_len = 11

    layer = BlockDiagonal(in_features=in_features, out_features=out_features, num_blocks=num_blocks)
    x = torch.randn(batch_size, seq_len, in_features)

    y = layer(x)

    assert y.shape == (batch_size, seq_len, out_features)
    assert torch.isfinite(y).all()

    print(f">>> Input shape: {x.shape}")
    print(f">>> Output shape: {y.shape}")
    print()


def test_block_diagonal_invalid_configuration():
    """Test that invalid block partition raises assertion."""
    print("Testing BlockDiagonal - Invalid Configuration")
    print("=" * 60)

    with pytest.raises(AssertionError):
        BlockDiagonal(in_features=6, out_features=10, num_blocks=3)

    print(">>> Invalid out_features/num_blocks correctly rejected")
    print()


def test_block_diagonal_gradient_flow():
    """Test gradient propagation through BlockDiagonal."""
    print("Testing BlockDiagonal - Gradient Flow")
    print("=" * 60)

    torch.manual_seed(0)
    layer = BlockDiagonal(in_features=6, out_features=12, num_blocks=3)
    x = torch.randn(4, 5, 6, requires_grad=True)

    y = layer(x)
    loss = y.pow(2).mean()
    loss.backward()

    assert x.grad is not None
    assert x.grad.abs().sum() > 0

    for param in layer.parameters():
        assert param.grad is not None

    print(">>> Backward pass OK")
    print()


if __name__ == "__main__":
    test_block_diagonal_creation_and_shape()
    test_block_diagonal_invalid_configuration()
    test_block_diagonal_gradient_flow()
    print("All BlockDiagonal tests passed!")
