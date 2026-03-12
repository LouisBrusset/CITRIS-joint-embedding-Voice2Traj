"""
Unit tests for sLSTMCell.
Tests forward pass shapes, finite outputs, and gradients.
"""

import pytest
import torch

from joint_embedding_voice2traj.model.x_lstm import sLSTMCell


def test_slstm_cell_forward_shapes():
    """Test sLSTMCell output shapes and finite values."""
    print("=" * 60)
    print("Testing sLSTMCell - Forward Shapes")
    print("=" * 60)

    batch = 8
    input_size = 16
    hidden_size = 16

    cell = sLSTMCell(input_size=input_size, hidden_size=hidden_size, num_heads=4)

    x_t = torch.randn(batch, input_size)
    h_prev = torch.zeros(batch, hidden_size)
    c_prev = torch.zeros(batch, hidden_size)
    n_prev = torch.zeros(batch, hidden_size)
    m_prev = torch.zeros(batch, hidden_size)

    h_t, c_t, n_t, m_t = cell(x_t, h_prev, c_prev, n_prev, m_prev)

    assert h_t.shape == (batch, hidden_size)
    assert c_t.shape == (batch, hidden_size)
    assert n_t.shape == (batch, hidden_size)
    assert m_t.shape == (batch, hidden_size)

    assert torch.isfinite(h_t).all()
    assert torch.isfinite(c_t).all()
    assert torch.isfinite(n_t).all()
    assert torch.isfinite(m_t).all()

    print(f">>> h_t shape: {h_t.shape}")
    print(f">>> c_t shape: {c_t.shape}")
    print(f">>> n_t shape: {n_t.shape}")
    print(f">>> m_t shape: {m_t.shape}")
    print()


def test_slstm_cell_invalid_heads():
    """Test that hidden_size must be divisible by num_heads."""
    print("Testing sLSTMCell - Invalid Head Configuration")
    print("=" * 60)

    with pytest.raises(AssertionError):
        sLSTMCell(input_size=10, hidden_size=10, num_heads=3)

    print(">>> Invalid hidden_size/num_heads correctly rejected")
    print()


def test_slstm_cell_gradient_flow():
    """Test gradient flow through sLSTMCell parameters."""
    print("Testing sLSTMCell - Gradient Flow")
    print("=" * 60)

    torch.manual_seed(0)
    batch = 4
    input_size = 12
    hidden_size = 12

    cell = sLSTMCell(input_size=input_size, hidden_size=hidden_size, num_heads=3)

    x_t = torch.randn(batch, input_size, requires_grad=True)
    h_prev = torch.zeros(batch, hidden_size)
    c_prev = torch.zeros(batch, hidden_size)
    n_prev = torch.zeros(batch, hidden_size)
    m_prev = torch.zeros(batch, hidden_size)

    h_t, c_t, n_t, m_t = cell(x_t, h_prev, c_prev, n_prev, m_prev)
    loss = h_t.pow(2).mean() + c_t.pow(2).mean() + n_t.pow(2).mean() + m_t.pow(2).mean()
    loss.backward()

    assert x_t.grad is not None
    assert x_t.grad.abs().sum() > 0

    for param in cell.parameters():
        assert param.grad is not None

    print(">>> Backward pass OK")
    print()


if __name__ == "__main__":
    test_slstm_cell_forward_shapes()
    test_slstm_cell_invalid_heads()
    test_slstm_cell_gradient_flow()
    print("All sLSTMCell tests passed!")
