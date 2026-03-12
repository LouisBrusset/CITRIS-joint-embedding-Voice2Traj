"""
Unit tests for InfoNCELoss.
"""

import torch

from joint_embedding_voice2traj.model.ffnn_contrastive import InfoNCELoss


def test_info_nce_loss_scalar_and_finite():
    """Test loss returns a finite scalar tensor."""
    criterion = InfoNCELoss(temperature=0.07)

    voice = torch.randn(16, 32)
    traj = torch.randn(16, 32)

    loss = criterion(voice, traj)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_info_nce_loss_lower_for_aligned_pairs_than_shuffled():
    """Test that aligned pairs yield lower loss than shuffled pairs."""
    torch.manual_seed(42)
    criterion = InfoNCELoss(temperature=0.07)

    base = torch.randn(24, 48)
    voice = base.clone()
    traj_aligned = base.clone()
    traj_shuffled = base[torch.randperm(base.size(0))]

    loss_aligned = criterion(voice, traj_aligned)
    loss_shuffled = criterion(voice, traj_shuffled)

    assert loss_aligned < loss_shuffled


def test_info_nce_loss_gradient_flow():
    """Test gradients flow to both embedding inputs."""
    criterion = InfoNCELoss(temperature=0.1)

    voice = torch.randn(12, 20, requires_grad=True)
    traj = torch.randn(12, 20, requires_grad=True)

    loss = criterion(voice, traj)
    loss.backward()

    assert voice.grad is not None
    assert traj.grad is not None
    assert voice.grad.abs().sum() > 0
    assert traj.grad.abs().sum() > 0


if __name__ == "__main__":
    test_info_nce_loss_scalar_and_finite()
    test_info_nce_loss_lower_for_aligned_pairs_than_shuffled()
    test_info_nce_loss_gradient_flow()
    print("All InfoNCE loss tests passed!")
