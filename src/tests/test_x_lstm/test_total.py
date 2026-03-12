"""
Lightweight integration test for xLSTM end-to-end behavior.
"""

import torch

from joint_embedding_voice2traj.model.x_lstm import TrajectoryMSELoss, xLSTM


def test_xlstm_end_to_end_inference_and_loss():
    """Test complete inference and loss computation pipeline."""
    print("=" * 60)
    print("Testing xLSTM - End-to-End")
    print("=" * 60)

    torch.manual_seed(42)

    model = xLSTM(
        input_size=6,
        hidden_size=32,
        num_blocks=4,
        block_types=['s', 'm', 's', 'm'],
        num_heads=4,
        head_dim=8,
        prediction_steps=1,
    )

    criterion = TrajectoryMSELoss(batch_average=False)

    x = torch.randn(8, 11, 6)
    target = torch.randn(8, 1, 6)

    pred = model(x)
    loss = criterion(pred, target)

    assert pred.shape == (8, 1, 6)
    assert loss.shape == (8,)
    assert torch.isfinite(pred).all()
    assert torch.isfinite(loss).all()

    print(f">>> Prediction shape: {pred.shape}")
    print(f">>> Loss shape: {loss.shape}")
    print(">>> End-to-end pipeline OK")
    print()


if __name__ == "__main__":
    test_xlstm_end_to_end_inference_and_loss()
    print("xLSTM total test passed!")
