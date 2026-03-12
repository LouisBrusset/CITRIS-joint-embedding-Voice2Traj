import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np


class FFNN(nn.Module):
    """
    Simple feed-forward neural network with configurable hidden layers.
    Maps an input feature vector to an output embedding.
    
    Args:
        input_dim (int): Dimension of input features.
        output_dim (int): Dimension of output embedding (common space).
        hidden_dims (list of int): List with sizes of hidden layers. Default [256] (one hidden layer).
        activation (nn.Module): Activation function (default nn.ReLU()).
        use_batch_norm (bool): If True, add batch norm after each linear (before activation).
    """
    def __init__(self, input_dim, output_dim, hidden_dims=[256], activation=nn.ReLU(), use_batch_norm=False):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for i, h_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(h_dim))
            layers.append(activation)
            prev_dim = h_dim
        # Final projection to common space
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_dim)
        Returns:
            torch.Tensor: Embedding of shape (batch_size, output_dim)
        """
        return self.net(x)


class InfoNCELoss(nn.Module):
    """
    Computes the symmetric InfoNCE loss between two sets of embeddings.
    For each sample i, the positive pair is (voice_i, traj_i). All other
    combinations (i, j) with i != j are treated as negatives.
    
    The loss for one direction (voice -> trajectory) is:
        L_i = -log( exp(sim(voice_i, traj_i)/tau) / sum_j exp(sim(voice_i, traj_j)/tau) )
    The final loss is the average over both directions.

    Args:
        temperature (float): Scale factor for logits (default 0.07).
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, voice_emb, traj_emb):
        """
        Args:
            voice_emb (torch.Tensor): Voice embeddings, shape (batch_size, embed_dim)
            traj_emb  (torch.Tensor): Trajectory embeddings, shape (batch_size, embed_dim)
        Returns:
            torch.Tensor: Scalar loss.
        """
        batch_size = voice_emb.size(0)
        # Normalize embeddings to unit length (cosine similarity)
        voice_emb = F.normalize(voice_emb, p=2, dim=1)
        traj_emb  = F.normalize(traj_emb,  p=2, dim=1)

        # Compute similarity matrix (batch_size x batch_size)
        # sim_matrix[i,j] = (voice_i · traj_j) / temperature
        sim_matrix = torch.matmul(voice_emb, traj_emb.T) / self.temperature

        # Labels: positive pairs are the diagonal entries (index 0,1,2,...)
        labels = torch.arange(batch_size, device=voice_emb.device)

        # Loss for voice->trajectory direction (rows of sim_matrix)
        loss_voice = F.cross_entropy(sim_matrix, labels)
        # Loss for trajectory->voice direction (columns of sim_matrix)
        loss_traj  = F.cross_entropy(sim_matrix.T, labels)

        # Symmetric loss
        return (loss_voice + loss_traj) / 2.0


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