"""
Unit tests for xLSTM training behavior.
Includes a short training loop on synthetic trajectories similar to x_lstm.py example.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset

from joint_embedding_voice2traj.model.x_lstm import TrajectoryMSELoss, xLSTM


def _make_synthetic_trajectories(
    batch_size: int,
    seq_len_total: int = 12,
    input_size: int = 6,
    noise_std: float = 0.1,
) -> torch.Tensor:
    """Create synthetic trajectories with linear motion + constant acceleration + noise."""
    trajectories = []
    for _ in range(batch_size):
        pos0 = torch.randn(3) * 10.0
        vel0 = torch.randn(3) * 2.0
        acc = torch.randn(3) * 0.5

        seq = []
        for t in range(seq_len_total):
            pos = pos0 + vel0 * t + 0.5 * acc * (t ** 2)
            noise = torch.randn(input_size) * noise_std
            seq.append(torch.cat([pos, acc]) + noise)
        trajectories.append(torch.stack(seq))

    return torch.stack(trajectories)  # (batch, seq_len_total, input_size)


def test_simple_training_on_synthetic_trajectories():
    """Run a short xLSTM training loop on synthetic trajectories and verify finite loss."""
    print("=" * 60)
    print("Testing xLSTM - Simple Training on Synthetic Trajectories")
    print("=" * 60)

    torch.manual_seed(0)

    input_size = 6
    hidden_size = 32
    prediction_steps = 1
    batch_size = 16
    n_samples = 64
    n_epochs = 2

    model = xLSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_blocks=2,
        block_types=['s', 'm'],
        num_heads=4,
        head_dim=8,
        prediction_steps=prediction_steps,
    )

    criterion = TrajectoryMSELoss(batch_average=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    traj = _make_synthetic_trajectories(batch_size=n_samples, seq_len_total=12, input_size=input_size)
    x = traj[:, :11, :]      # (n_samples, 11, 6)
    y = traj[:, 11:, :]      # (n_samples, 1, 6)

    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    initial_loss = None
    final_loss = None

    model.train()
    for epoch in range(n_epochs):
        for batch_idx, (batch_x, batch_y) in enumerate(dataloader):
            pred = model(batch_x)
            loss = criterion(pred, batch_y)

            if initial_loss is None:
                initial_loss = float(loss.item())
            final_loss = float(loss.item())

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch_idx == 0:
                print(f"Epoch {epoch + 1} - First batch loss: {loss.item():.6f}")

    assert initial_loss is not None
    assert final_loss is not None
    assert torch.isfinite(torch.tensor(initial_loss))
    assert torch.isfinite(torch.tensor(final_loss))

    print(f">>> Initial loss: {initial_loss:.6f}")
    print(f">>> Final loss: {final_loss:.6f}")
    print(">>> Training loop completed with finite losses")
    print()


def test_training_backward_produces_gradients():
    """Test that one training step produces gradients for trainable parameters."""
    print("Testing xLSTM - One-step Gradient Check")
    print("=" * 60)

    torch.manual_seed(1)

    model = xLSTM(
        input_size=6,
        hidden_size=24,
        num_blocks=2,
        block_types=['s', 'm'],
        num_heads=3,
        head_dim=8,
        prediction_steps=1,
    )

    criterion = TrajectoryMSELoss(batch_average=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    traj = _make_synthetic_trajectories(batch_size=8)
    batch_x = traj[:, :11, :]
    batch_y = traj[:, 11:, :]

    pred = model(batch_x)
    loss = criterion(pred, batch_y)

    optimizer.zero_grad()
    loss.backward()

    grad_sum = 0.0
    for param in model.parameters():
        if param.grad is not None:
            grad_sum += float(param.grad.abs().sum().item())

    assert grad_sum > 0.0

    optimizer.step()

    print(f">>> Gradient L1 sum: {grad_sum:.6f}")
    print(">>> One-step optimization OK")
    print()


if __name__ == "__main__":
    test_simple_training_on_synthetic_trajectories()
    test_training_backward_produces_gradients()
    print("All xLSTM training tests passed!")
