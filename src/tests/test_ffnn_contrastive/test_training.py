"""
Unit tests for short training behavior of FFNN + InfoNCELoss.
"""

import torch
from torch.utils.data import DataLoader

from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN, InfoNCELoss, PairDataset


def _make_correlated_features(n_samples: int, voice_dim: int, traj_dim: int):
    """Create correlated synthetic voice and trajectory features."""
    torch.manual_seed(0)
    latent = torch.randn(n_samples, min(voice_dim, traj_dim))
    voice = torch.randn(n_samples, voice_dim)
    traj = torch.randn(n_samples, traj_dim)

    voice[:, : latent.size(1)] = latent + 0.05 * torch.randn_like(latent)
    traj[:, : latent.size(1)] = latent + 0.05 * torch.randn_like(latent)
    return voice, traj


def test_short_contrastive_training_loop():
    """Run a short contrastive training loop and verify finite losses."""
    print("=" * 60)
    print("Testing FFNN Contrastive - Short Training Loop")
    print("=" * 60)

    voice_dim = 64
    traj_dim = 32
    embed_dim = 48

    voice_feats, traj_feats = _make_correlated_features(96, voice_dim, traj_dim)
    dataset = PairDataset(voice_feats, traj_feats)
    loader = DataLoader(dataset, batch_size=24, shuffle=True)

    voice_encoder = FFNN(input_dim=voice_dim, output_dim=embed_dim, hidden_dims=[128])
    traj_encoder = FFNN(input_dim=traj_dim, output_dim=embed_dim, hidden_dims=[128])
    criterion = InfoNCELoss(temperature=0.07)
    optimizer = torch.optim.Adam(list(voice_encoder.parameters()) + list(traj_encoder.parameters()), lr=1e-3)

    first_loss = None
    last_loss = None

    for epoch in range(2):
        for batch_idx, (voice_batch, traj_batch) in enumerate(loader):
            voice_emb = voice_encoder(voice_batch)
            traj_emb = traj_encoder(traj_batch)
            loss = criterion(voice_emb, traj_emb)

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


def test_single_step_backward_produces_gradients():
    """Test one optimization step produces non-zero gradients."""
    voice_encoder = FFNN(input_dim=20, output_dim=12, hidden_dims=[32])
    traj_encoder = FFNN(input_dim=10, output_dim=12, hidden_dims=[32])
    criterion = InfoNCELoss(temperature=0.1)

    voice_batch = torch.randn(16, 20)
    traj_batch = torch.randn(16, 10)

    voice_emb = voice_encoder(voice_batch)
    traj_emb = traj_encoder(traj_batch)
    loss = criterion(voice_emb, traj_emb)

    loss.backward()

    grad_sum = 0.0
    for model in (voice_encoder, traj_encoder):
        for param in model.parameters():
            if param.grad is not None:
                grad_sum += float(param.grad.abs().sum().item())

    assert grad_sum > 0.0


if __name__ == "__main__":
    test_short_contrastive_training_loop()
    test_single_step_backward_produces_gradients()
    print("All FFNN contrastive training tests passed!")
