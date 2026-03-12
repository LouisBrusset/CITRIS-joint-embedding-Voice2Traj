"""
Unit tests for TimeSeriesDataset and pad_collate utilities.
"""

import numpy as np
import torch

from joint_embedding_voice2traj.model.lstm_normal import TimeSeriesDataset, pad_collate


def test_time_series_dataset_tensor_conversion_and_length():
    """Test that dataset converts to float32 tensors and reports correct length."""
    samples = [
        (np.random.randn(5, 2), np.random.randn(3, 1)),
        (np.random.randn(7, 2), np.random.randn(3, 1)),
    ]

    dataset = TimeSeriesDataset(samples)

    assert len(dataset) == 2
    x0, y0 = dataset[0]
    assert isinstance(x0, torch.Tensor)
    assert isinstance(y0, torch.Tensor)
    assert x0.dtype == torch.float32
    assert y0.dtype == torch.float32


def test_time_series_dataset_transform_application():
    """Test optional transform application on both input and target."""
    samples = [(np.ones((4, 2)), np.ones((2, 1)))]
    dataset = TimeSeriesDataset(samples, transform=lambda t: t + 2.0)

    x, y = dataset[0]
    assert torch.allclose(x, torch.full((4, 2), 3.0))
    assert torch.allclose(y, torch.full((2, 1), 3.0))


def test_pad_collate_batch_first_true():
    """Test pad_collate output shapes and lengths with batch_first=True."""
    batch = [
        (torch.randn(3, 2), torch.randn(2, 1)),
        (torch.randn(5, 2), torch.randn(4, 1)),
        (torch.randn(4, 2), torch.randn(1, 1)),
    ]

    x_padded, y_padded, x_lengths, y_lengths = pad_collate(batch, batch_first=True, padding_value=0.0)

    assert x_padded.shape == (3, 5, 2)
    assert y_padded.shape == (3, 4, 1)
    assert x_lengths == [3, 5, 4]
    assert y_lengths == [2, 4, 1]


def test_pad_collate_batch_first_false():
    """Test pad_collate output shapes with batch_first=False."""
    batch = [
        (torch.randn(2, 3), torch.randn(3, 2)),
        (torch.randn(4, 3), torch.randn(1, 2)),
    ]

    x_padded, y_padded, x_lengths, y_lengths = pad_collate(batch, batch_first=False, padding_value=-1.0)

    assert x_padded.shape == (4, 2, 3)
    assert y_padded.shape == (3, 2, 2)
    assert x_lengths == [2, 4]
    assert y_lengths == [3, 1]
