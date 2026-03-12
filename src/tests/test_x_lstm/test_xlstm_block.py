"""
Unit tests for xLSTMBlock.
Tests both 's' and 'm' block types, residual shape consistency, and gradients.
"""

import pytest
import torch

from joint_embedding_voice2traj.model.x_lstm import xLSTMBlock


def test_xlstm_block_forward_slstm():
    """Test forward pass for xLSTMBlock with sLSTM cell."""
    print("=" * 60)
    print("Testing xLSTMBlock - sLSTM")
    print("=" * 60)

    batch = 6
    seq_len = 11
    hidden_size = 16

    block = xLSTMBlock(cell_type='s', input_size=hidden_size, hidden_size=hidden_size, num_heads=4)
    x = torch.randn(batch, seq_len, hidden_size)

    out, states = block(x)

    assert out.shape == (batch, seq_len, hidden_size)
    assert len(states) == 4
    h, c, n, m = states
    assert h.shape == (batch, hidden_size)
    assert c.shape == (batch, hidden_size)
    assert n.shape == (batch, hidden_size)
    assert m.shape == (batch, hidden_size)
    assert torch.isfinite(out).all()

    print(f">>> Output shape: {out.shape}")
    print(">>> sLSTM states validated")
    print()


def test_xlstm_block_forward_mlstm():
    """Test forward pass for xLSTMBlock with mLSTM cell."""
    print("Testing xLSTMBlock - mLSTM")
    print("=" * 60)

    batch = 6
    seq_len = 11
    hidden_size = 16

    block = xLSTMBlock(cell_type='m', input_size=hidden_size, hidden_size=hidden_size, head_dim=8)
    x = torch.randn(batch, seq_len, hidden_size)

    out, states = block(x)

    assert out.shape == (batch, seq_len, hidden_size)
    assert len(states) == 2
    c, n = states
    assert c.shape == (batch, hidden_size, hidden_size)
    assert n.shape == (batch, hidden_size)
    assert torch.isfinite(out).all()

    print(f">>> Output shape: {out.shape}")
    print(">>> mLSTM states validated")
    print()


def test_xlstm_block_invalid_cell_type():
    """Test invalid cell type rejection."""
    print("Testing xLSTMBlock - Invalid Cell Type")
    print("=" * 60)

    with pytest.raises(ValueError):
        xLSTMBlock(cell_type='x', input_size=8, hidden_size=8)

    print(">>> Invalid cell_type correctly rejected")
    print()


def test_xlstm_block_gradient_flow():
    """Test gradients through xLSTMBlock."""
    print("Testing xLSTMBlock - Gradient Flow")
    print("=" * 60)

    torch.manual_seed(0)
    block = xLSTMBlock(cell_type='s', input_size=12, hidden_size=12, num_heads=3)
    x = torch.randn(4, 7, 12, requires_grad=True)

    out, _ = block(x)
    loss = out.pow(2).mean()
    loss.backward()

    assert x.grad is not None
    assert x.grad.abs().sum() > 0
    for param in block.parameters():
        assert param.grad is not None

    print(">>> Backward pass OK")
    print()


if __name__ == "__main__":
    test_xlstm_block_forward_slstm()
    test_xlstm_block_forward_mlstm()
    test_xlstm_block_invalid_cell_type()
    test_xlstm_block_gradient_flow()
    print("All xLSTMBlock tests passed!")
