"""
Lightweight integration test for normal LSTM end-to-end behavior.
"""

import torch

from joint_embedding_voice2traj.model.lstm_normal import LSTMPredictor


def test_lstm_normal_end_to_end_inference_and_loss():
    """Test complete inference and loss computation pipeline."""
    print("=" * 60)
    print("Testing LSTM Normal - End-to-End")
    print("=" * 60)

    torch.manual_seed(42)

    model = LSTMPredictor(
        input_size=6,
        hidden_size=24,
        output_size=6,
        prediction_horizon=1,
        num_series_layers=2,
        num_parallel=2,
        parallel_combine="concat",
        dropout=0.1,
        batch_first=True,
    )

    x = torch.randn(8, 11, 6)
    target = torch.randn(8, 1, 6)

    pred, hidden = model(x)
    loss = torch.nn.functional.mse_loss(pred, target)

    assert pred.shape == (8, 1, 6)
    assert len(hidden) == 2
    assert torch.isfinite(pred).all()
    assert torch.isfinite(loss)

    print(f">>> Prediction shape: {pred.shape}")
    print(f">>> Loss value: {float(loss.item()):.6f}")
    print(">>> End-to-end pipeline OK")
    print()


if __name__ == "__main__":
    test_lstm_normal_end_to_end_inference_and_loss()
    print("LSTM normal total test passed!")
