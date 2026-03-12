"""
Unit tests for LSTMPredictor training behavior.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset

from joint_embedding_voice2traj.model.lstm_normal import LSTMPredictor


def _make_sequence_dataset(n_samples: int, seq_len: int, input_size: int, horizon: int, output_size: int):
    """Create a synthetic dataset for next-step horizon prediction."""
    x = torch.randn(n_samples, seq_len, input_size)
    y = torch.randn(n_samples, horizon, output_size)
    return TensorDataset(x, y)


def test_lstm_predictor_short_training_loop():
    """Run a short training loop and verify finite losses."""
    print("=" * 60)
    print("Testing LSTMPredictor - Short Training Loop")
    print("=" * 60)

    torch.manual_seed(0)

    model = LSTMPredictor(
        input_size=6,
        hidden_size=20,
        output_size=6,
        prediction_horizon=2,
        num_series_layers=2,
        num_parallel=2,
        parallel_combine="concat",
        dropout=0.1,
        batch_first=True,
    )

    dataset = _make_sequence_dataset(n_samples=48, seq_len=11, input_size=6, horizon=2, output_size=6)
    loader = DataLoader(dataset, batch_size=12, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    first_loss = None
    last_loss = None

    model.train()
    for epoch in range(2):
        for batch_idx, (batch_x, batch_y) in enumerate(loader):
            pred, _ = model(batch_x)
            loss = criterion(pred, batch_y)

            if first_loss is None:
                first_loss = float(loss.item())
            last_loss = float(loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch_idx == 0:
                print(f"Epoch {epoch + 1} - First batch loss: {loss.item():.6f}")

    assert first_loss is not None
    assert last_loss is not None
    assert torch.isfinite(torch.tensor(first_loss))
    assert torch.isfinite(torch.tensor(last_loss))


def test_lstm_predictor_single_step_backward_has_gradients():
    """Test one-step backward pass produces non-zero gradients."""
    torch.manual_seed(1)

    model = LSTMPredictor(
        input_size=5,
        hidden_size=12,
        output_size=5,
        prediction_horizon=1,
        num_series_layers=1,
        num_parallel=3,
        parallel_combine="mean",
        batch_first=True,
    )

    x = torch.randn(8, 9, 5)
    y = torch.randn(8, 1, 5)

    pred, _ = model(x)
    loss = torch.nn.functional.mse_loss(pred, y)

    loss.backward()

    grad_norm = 0.0
    for param in model.parameters():
        if param.grad is not None:
            grad_norm += float(param.grad.abs().sum().item())

    assert grad_norm > 0.0


if __name__ == "__main__":
    test_lstm_predictor_short_training_loop()
    test_lstm_predictor_single_step_backward_has_gradients()
    print("All LSTM training tests passed!")
