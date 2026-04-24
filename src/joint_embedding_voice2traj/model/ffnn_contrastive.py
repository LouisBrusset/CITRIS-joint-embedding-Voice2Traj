import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np


class FFNN(nn.Module):
    """
    Feed-forward projector: maps a modality embedding to the joint space.

    Args:
        input_dim: Dimension of input features.
        output_dim: Dimension of the joint embedding space.
        hidden_dims: Sizes of hidden layers (default one layer [4096]).
        activation: Activation function (default GELU).
        dropout: Dropout rate applied after each hidden activation (default 0.0).
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: list[int] | None = None,
        activation: nn.Module | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256]
        if activation is None:
            activation = nn.GELU()

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(activation)
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InfoNCELoss(nn.Module):
    """
    Symmetric InfoNCE (CLIP-style) contrastive loss with learnable temperature.

    For batch index i, the positive pair is (voice_i, traj_i). All cross-pairs
    (i, j≠i) are negatives. The loss is the average of both directions:
        L = (L_{v→t} + L_{t→v}) / 2

    Args:
        temperature: Initial temperature τ (default 0.07).
        learnable: If True, τ is a learnable scalar parameter (log-parameterised,
                   clamped to [0.01, 100] for stability).
    """
    def __init__(self, temperature: float = 0.07, learnable: bool = True):
        super().__init__()
        if learnable:
            self.log_temp = nn.Parameter(torch.tensor(temperature).log())
        else:
            self.register_buffer("log_temp", torch.tensor(temperature).log())

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temp.exp().clamp(min=0.04, max=100.0)

    def forward(
        self,
        voice_emb: torch.Tensor,   # (B, D)
        traj_emb: torch.Tensor,    # (B, D)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            loss:        scalar — symmetric InfoNCE
            loss_v2t:    scalar — voice→traj direction
            loss_t2v:    scalar — traj→voice direction
        """
        B = voice_emb.size(0)
        v = F.normalize(voice_emb, p=2, dim=1)
        t = F.normalize(traj_emb,  p=2, dim=1)

        sim = torch.matmul(v, t.T) / self.temperature   # (B, B)
        labels = torch.arange(B, device=v.device)

        loss_v2t = F.cross_entropy(sim,   labels)
        loss_t2v = F.cross_entropy(sim.T, labels)
        loss = (loss_v2t + loss_t2v) / 2.0
        return loss, loss_v2t, loss_t2v


class PairDataset(Dataset):
    """
    Dataset that holds precomputed voice and trajectory features.
    Each sample returns a pair (voice_feat, traj_feat) belonging to the same source.

    Args:
        voice_feats (np.ndarray or torch.Tensor): Shape (N, A) where A is voice feature dim.
        traj_feats  (np.ndarray or torch.Tensor): Shape (N, B) where B is trajectory feature dim.
    """
    def __init__(self, voice_feats, traj_feats):
        assert len(voice_feats) == len(traj_feats), \
            "Voice and trajectory feature sets must have same length."
        # Convert to torch tensors if necessary
        if isinstance(voice_feats, np.ndarray):
            voice_feats = torch.from_numpy(voice_feats).float()
        if isinstance(traj_feats, np.ndarray):
            traj_feats = torch.from_numpy(traj_feats).float()
        self.voice_feats = voice_feats
        self.traj_feats  = traj_feats

    def __len__(self):
        return len(self.voice_feats)

    def __getitem__(self, idx):
        return self.voice_feats[idx], self.traj_feats[idx]



if __name__ == "__main__":
    # Hyperparameters
    A = 128   # voice feature dimension (output of transformer)
    B = 64    # trajectory feature dimension (output of LSTM)
    C = 256   # common embedding dimension (higher than A and B)

    batch_size = 32
    epochs = 10
    lr = 1e-3
    temperature = 0.07

    # Dummy data
    N = 1000  # number of samples
    voice_features = np.random.randn(N, A).astype(np.float32)
    traj_features  = np.random.randn(N, B).astype(np.float32)

    dataset = PairDataset(voice_features, traj_features)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    voice_encoder = FFNN(input_dim=A, output_dim=C, hidden_dims=[512], activation=nn.ReLU())
    traj_encoder  = FFNN(input_dim=B, output_dim=C, hidden_dims=[512], activation=nn.ReLU())
    criterion = InfoNCELoss(temperature=temperature)
    optimizer = torch.optim.Adam(list(voice_encoder.parameters()) + list(traj_encoder.parameters()), lr=lr)

    # Training loop
    for epoch in range(epochs):
        total_loss = 0.0
        for voice_batch, traj_batch in dataloader:
            # Forward pass
            voice_emb = voice_encoder(voice_batch)   # (batch, C)
            traj_emb  = traj_encoder(traj_batch)     # (batch, C)
            loss = criterion(voice_emb, traj_emb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

    print("Training finished.")