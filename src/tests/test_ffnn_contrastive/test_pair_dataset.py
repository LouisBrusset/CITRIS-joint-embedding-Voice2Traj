"""
Unit tests for PairDataset.
"""

import numpy as np
import pytest
import torch

from joint_embedding_voice2traj.model.ffnn_contrastive import PairDataset


def test_pair_dataset_from_numpy():
    """Test numpy inputs are converted to float tensors with correct shapes."""
    voice = np.random.randn(30, 128).astype(np.float32)
    traj = np.random.randn(30, 64).astype(np.float32)

    dataset = PairDataset(voice, traj)

    assert len(dataset) == 30
    v0, t0 = dataset[0]
    assert isinstance(v0, torch.Tensor)
    assert isinstance(t0, torch.Tensor)
    assert v0.dtype == torch.float32
    assert t0.dtype == torch.float32
    assert v0.shape == (128,)
    assert t0.shape == (64,)


def test_pair_dataset_from_torch_tensors():
    """Test torch tensor inputs are accepted as-is."""
    voice = torch.randn(12, 10)
    traj = torch.randn(12, 6)

    dataset = PairDataset(voice, traj)

    v, t = dataset[5]
    assert v.shape == (10,)
    assert t.shape == (6,)


def test_pair_dataset_mismatched_lengths_raises():
    """Test dataset rejects mismatched sample counts."""
    voice = np.random.randn(10, 8).astype(np.float32)
    traj = np.random.randn(9, 4).astype(np.float32)

    with pytest.raises(AssertionError):
        PairDataset(voice, traj)


if __name__ == "__main__":
    test_pair_dataset_from_numpy()
    test_pair_dataset_from_torch_tensors()
    test_pair_dataset_mismatched_lengths_raises()
    print("All PairDataset tests passed!")