"""
Lightweight integration test for FFNN contrastive end-to-end behavior.
"""

import torch

from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN, InfoNCELoss


def test_ffnn_contrastive_end_to_end_inference_and_loss():
    """Test complete dual-encoder inference and symmetric InfoNCE loss."""
    print("=" * 60)
    print("Testing FFNN Contrastive - End-to-End")
    print("=" * 60)

    torch.manual_seed(42)

    voice_encoder = FFNN(input_dim=128, output_dim=64, hidden_dims=[256])
    traj_encoder = FFNN(input_dim=64, output_dim=64, hidden_dims=[128])
    criterion = InfoNCELoss(temperature=0.07)

    voice_x = torch.randn(8, 128)
    traj_x = torch.randn(8, 64)

    voice_emb = voice_encoder(voice_x)
    traj_emb = traj_encoder(traj_x)
    loss = criterion(voice_emb, traj_emb)

    assert voice_emb.shape == (8, 64)
    assert traj_emb.shape == (8, 64)
    assert torch.isfinite(voice_emb).all()
    assert torch.isfinite(traj_emb).all()
    assert torch.isfinite(loss)

    print(f">>> Voice embedding shape: {voice_emb.shape}")
    print(f">>> Trajectory embedding shape: {traj_emb.shape}")
    print(f">>> Loss value: {float(loss.item()):.6f}")
    print(">>> End-to-end pipeline OK")
    print()


if __name__ == "__main__":
    test_ffnn_contrastive_end_to_end_inference_and_loss()
    print("FFNN contrastive total test passed!")
