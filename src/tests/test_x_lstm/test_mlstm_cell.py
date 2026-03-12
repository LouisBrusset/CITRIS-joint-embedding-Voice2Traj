"""
Unit tests for mLSTMCell.
Tests forward pass shapes, finite outputs, and gradient flow.
"""

import torch

from joint_embedding_voice2traj.model.x_lstm import mLSTMCell


def test_mlstm_cell_forward_shapes():
    """Test mLSTMCell output shapes and finite values."""
    print("=" * 60)
    print("Testing mLSTMCell - Forward Shapes")
    print("=" * 60)

    batch = 8
    input_size = 16
    hidden_size = 16

    cell = mLSTMCell(input_size=input_size, hidden_size=hidden_size, head_dim=8)

    x_t = torch.randn(batch, input_size)
    c_prev = torch.zeros(batch, hidden_size, hidden_size)
    n_prev = torch.zeros(batch, hidden_size)

    h_t, c_t, n_t = cell(x_t, c_prev, n_prev)

    assert h_t.shape == (batch, hidden_size)
    assert c_t.shape == (batch, hidden_size, hidden_size)
    assert n_t.shape == (batch, hidden_size)

    assert torch.isfinite(h_t).all()
    assert torch.isfinite(c_t).all()
    assert torch.isfinite(n_t).all()

    print(f">>> h_t shape: {h_t.shape}")
    print(f">>> c_t shape: {c_t.shape}")
    print(f">>> n_t shape: {n_t.shape}")
    print()


def test_mlstm_cell_gradient_flow():
    """Test gradient flow through mLSTMCell."""
    print("Testing mLSTMCell - Gradient Flow")
    print("=" * 60)

    torch.manual_seed(0)
    batch = 4
    input_size = 12
    hidden_size = 12

    cell = mLSTMCell(input_size=input_size, hidden_size=hidden_size, head_dim=6)

    x_t = torch.randn(batch, input_size, requires_grad=True)
    c_prev = torch.zeros(batch, hidden_size, hidden_size)
    n_prev = torch.zeros(batch, hidden_size)

    h_t, c_t, n_t = cell(x_t, c_prev, n_prev)
    loss = h_t.pow(2).mean() + c_t.pow(2).mean() + n_t.pow(2).mean()
    loss.backward()

    assert x_t.grad is not None
    assert x_t.grad.abs().sum() > 0

    for param in cell.parameters():
        assert param.grad is not None

    print(">>> Backward pass OK")
    print()


if __name__ == "__main__":
    test_mlstm_cell_forward_shapes()
    test_mlstm_cell_gradient_flow()
    print("All mLSTMCell tests passed!")
