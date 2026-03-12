"""
Unit tests for TrajectoryMSELoss.
Tests per-sample and batch-averaged modes, and value ordering.
"""

import torch

from joint_embedding_voice2traj.model.x_lstm import TrajectoryMSELoss


def test_trajectory_mse_loss_per_sample_mode():
    """Test TrajectoryMSELoss in per-sample mode."""
    print("=" * 60)
    print("Testing TrajectoryMSELoss - Per-Sample Mode")
    print("=" * 60)

    batch = 8
    pred_steps = 2
    input_size = 6

    criterion = TrajectoryMSELoss(batch_average=False)

    pred = torch.randn(batch, pred_steps, input_size)
    target = torch.randn(batch, pred_steps, input_size)

    loss = criterion(pred, target)

    assert loss.shape == (batch,)
    assert torch.isfinite(loss).all()
    assert (loss >= 0).all()

    print(f">>> Loss shape: {loss.shape}")
    print(f">>> Loss range: [{loss.min():.6f}, {loss.max():.6f}]")
    print()


def test_trajectory_mse_loss_batch_average_mode():
    """Test TrajectoryMSELoss in batch-averaged mode."""
    print("Testing TrajectoryMSELoss - Batch Average Mode")
    print("=" * 60)

    batch = 8
    pred_steps = 1
    input_size = 6

    criterion = TrajectoryMSELoss(batch_average=True)

    pred = torch.randn(batch, pred_steps, input_size)
    target = torch.randn(batch, pred_steps, input_size)

    loss = criterion(pred, target)

    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0

    print(f">>> Scalar loss: {loss.item():.6f}")
    print()


def test_trajectory_mse_loss_perfect_vs_noisy():
    """Test that perfect predictions produce lower loss than noisy predictions."""
    print("Testing TrajectoryMSELoss - Perfect vs Noisy")
    print("=" * 60)

    batch = 8
    pred_steps = 2
    input_size = 6

    criterion = TrajectoryMSELoss(batch_average=True)
    target = torch.randn(batch, pred_steps, input_size)

    pred_perfect = target.clone()
    pred_noisy = target + 0.5 * torch.randn_like(target)

    loss_perfect = criterion(pred_perfect, target)
    loss_noisy = criterion(pred_noisy, target)

    assert loss_perfect < loss_noisy

    print(f">>> Loss (perfect): {loss_perfect.item():.6f}")
    print(f">>> Loss (noisy):   {loss_noisy.item():.6f}")
    print()


if __name__ == "__main__":
    test_trajectory_mse_loss_per_sample_mode()
    test_trajectory_mse_loss_batch_average_mode()
    test_trajectory_mse_loss_perfect_vs_noisy()
    print("All TrajectoryMSELoss tests passed!")
