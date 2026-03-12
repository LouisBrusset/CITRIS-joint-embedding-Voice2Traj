import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np


class LSTMPredictor(nn.Module):
    """
    LSTM model for multivariate time series prediction.
    Allows stacking multiple LSTM layers (in series) and using several
    independent LSTM branches in parallel, whose outputs are combined.
    """
    def __init__(
            self, 
            input_size: int, 
            hidden_size: int, 
            output_size: int, 
            prediction_horizon: int,
            num_series_layers: int = 1, 
            num_parallel: int = 1, 
            parallel_combine: str = 'concat',
            dropout: float = 0.0, 
            batch_first: bool = True
        ) -> None:
        """
        Args:
            input_size (int): Number of input features per time step.
            hidden_size (int): Hidden dimension of the LSTMs.
            output_size (int): Number of output features to predict per time step.
            prediction_horizon (int): Number of future time steps to predict.
            num_series_layers (int): Number of stacked LSTM layers.
            num_parallel (int): Number of parallel LSTM branches.
            parallel_combine (str): Method to combine branches: 'concat', 'sum', or 'mean'.
            dropout (float): Dropout rate between LSTM layers (if >1 layer).
            batch_first (bool): If True, input/output tensors have shape (batch, seq_len, features).
        """
        super().__init__()
        assert dropout == 0.0 or num_series_layers > 1, "Dropout only applies if num_series_layers > 1"
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.prediction_horizon = prediction_horizon
        self.num_series_layers = num_series_layers
        self.num_parallel = num_parallel
        self.parallel_combine = parallel_combine
        self.batch_first = batch_first

        self.parallel_lstms = nn.ModuleList()
        for _ in range(num_parallel):
            lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_series_layers,
                dropout=dropout if num_series_layers > 1 else 0,
                batch_first=batch_first
            )
            self.parallel_lstms.append(lstm)

        # Dimension after combining branches
        if parallel_combine == 'concat':
            combined_size = hidden_size * num_parallel
        elif parallel_combine in ['sum', 'mean']:
            combined_size = hidden_size
        else:
            raise ValueError("parallel_combine must be 'concat', 'sum', or 'mean'")

        # Final linear layer to produce predictions
        self.fc = nn.Linear(combined_size, output_size * prediction_horizon)

    def forward(self, x: torch.Tensor, hidden: list = None, truncate_length: int = None) -> tuple(torch.Tensor, list):
        """
        Forward pass.
        If truncate_length is None, processes the entire sequence at once (standard BPTT = Backpropagation Through Time).
        If truncate_length is specified, processes the input in chunks of this length, updating the hidden state between chunks (truncated BPTT).

        Args:
            x (torch.Tensor): Input tensor of shape
                (batch, seq_len, input_size) if batch_first=True,
                (seq_len, batch, input_size) else.
            hidden (list, optional): List of initial hidden states for each branch.
                Each element is a tuple (h0, c0) of shape (num_series_layers, batch, hidden_size).
                If None, initialized to zero.
            truncate_length (int, optional): If specified, processing is done in chunks of this length (for truncated BPTT).
                The hidden state is updated between chunks and must be provided.

        Returns:
            predictions (torch.Tensor): Predictions of shape
                (batch, prediction_horizon, output_size) if batch_first=True,
                else (prediction_horizon, batch, output_size).
            hidden (list): Final hidden states for each branch.
        """
        if truncate_length is None:
            # Full sequence processing (standard BPTT)
            outputs = []
            new_hidden = []
            for i, lstm in enumerate(self.parallel_lstms):
                branch_hidden = None if hidden is None else hidden[i]
                out, (h_n, c_n) = lstm(x, branch_hidden)
                new_hidden.append((h_n, c_n))
                # Last time step
                if self.batch_first:
                    last_out = out[:, -1, :]   # (batch, hidden_size)
                else:
                    last_out = out[-1, :, :]   # (batch, hidden_size)
                outputs.append(last_out)

            combined = self._combine_parallel(outputs)
            preds = self.fc(combined)  # (batch, output_size * prediction_horizon)
            preds = preds.view(-1, self.prediction_horizon, self.output_size)
            if not self.batch_first:
                preds = preds.transpose(0, 1)  # (horizon, batch, output_size)
            return preds, new_hidden

        else:
            # Chunk-based processing (truncated BPTT)
            seq_len_dim = 1 if self.batch_first else 0
            total_len = x.size(seq_len_dim)
            num_chunks = (total_len + truncate_length - 1) // truncate_length

            if hidden is None:
                # Initialize to zero if not provided
                batch_size = x.size(0) if self.batch_first else x.size(1)
                device = x.device
                hidden = self.init_hidden(batch_size, device)

            last_outputs = None
            for chunk_idx in range(num_chunks):
                start = chunk_idx * truncate_length
                end = min(start + truncate_length, total_len)

                if self.batch_first:
                    x_chunk = x[:, start:end, :]
                else:
                    x_chunk = x[start:end, :, :]

                new_hidden = []
                chunk_outputs = []
                for i, lstm in enumerate(self.parallel_lstms):
                    out, (h_n, c_n) = lstm(x_chunk, hidden[i])
                    new_hidden.append((h_n, c_n))
                    if chunk_idx == num_chunks - 1:  # last chunk
                        if self.batch_first:
                            last_out = out[:, -1, :]
                        else:
                            last_out = out[-1, :, :]
                        chunk_outputs.append(last_out)

                hidden = new_hidden
                if chunk_idx == num_chunks - 1:
                    last_outputs = chunk_outputs

            combined = self._combine_parallel(last_outputs)
            preds = self.fc(combined)
            preds = preds.view(-1, self.prediction_horizon, self.output_size)
            if not self.batch_first:
                preds = preds.transpose(0, 1)
            return preds, hidden

    def _combine_parallel(self, outputs):
        """
        Combine the outputs of parallel branches.

        Args:
            outputs (list of torch.Tensor): List of tensors (batch, hidden_size).

        Returns:
            torch.Tensor: Combined tensor of shape (batch, combined_size).
        """
        if self.parallel_combine == 'concat':
            return torch.cat(outputs, dim=-1)
        elif self.parallel_combine == 'sum':
            return torch.stack(outputs, dim=0).sum(dim=0)
        elif self.parallel_combine == 'mean':
            return torch.stack(outputs, dim=0).mean(dim=0)
        else:
            raise ValueError(f"Unknown combine method: {self.parallel_combine}")

    def init_hidden(self, batch_size, device):
        """
        Initialize hidden states for all parallel branches.

        Args:
            batch_size (int): Batch size.
            device (torch.device): Device (cpu/cuda).

        Returns:
            list: List of tuples (h0, c0) for each branch.
        """
        hidden = []
        for _ in range(self.num_parallel):
            h0 = torch.zeros(self.num_series_layers, batch_size, self.hidden_size, device=device)
            c0 = torch.zeros(self.num_series_layers, batch_size, self.hidden_size, device=device)
            hidden.append((h0, c0))
        return hidden


class TimeSeriesDataset(Dataset):
    """
    PyTorch Dataset for variable-length time series.
    Each sample is a tuple (input, target) where input and target are tensors
    of shapes (seq_len, input_size) and (target_len, output_size) respectively.
    """
    def __init__(self, samples, transform=None):
        """
        Args:
            samples (list of tuples): List of (input, target) where input and target are
                numpy arrays or tensors.
            transform (callable, optional): Transform to apply to each sample.
        """
        self.samples = [(torch.as_tensor(x, dtype=torch.float32),
                         torch.as_tensor(y, dtype=torch.float32)) for x, y in samples]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        if self.transform:
            x = self.transform(x)
            y = self.transform(y)
        return x, y


def pad_collate(batch, batch_first=True, padding_value=0.0):
    """
    Collation function for DataLoader that pads sequences in a batch to the same length.

    Args:
        batch (list of tuples): List of (x, y) returned by the Dataset.
        batch_first (bool): If True, returned tensors have shape (batch, max_len, feat).
        padding_value (float): Padding value.

    Returns:
        x_padded (torch.Tensor): Padded inputs.
        y_padded (torch.Tensor): Padded targets.
        x_lengths (list): Original lengths of inputs.
        y_lengths (list): Original lengths of targets.
    """
    x_list, y_list = zip(*batch)
    x_lengths = [x.size(0) for x in x_list]
    y_lengths = [y.size(0) for y in y_list]

    x_padded = nn.utils.rnn.pad_sequence(x_list, batch_first=batch_first, padding_value=padding_value)
    y_padded = nn.utils.rnn.pad_sequence(y_list, batch_first=batch_first, padding_value=padding_value)

    return x_padded, y_padded, x_lengths, y_lengths




if __name__ == "__main__":
    # Create dummy data
    # 3 time series of different lengths, each with 2 input variables
    # and we want to predict 1 output variable (e.g., temperature)
    seq1 = np.random.randn(50, 2)   # 50 time steps, 2 features
    seq2 = np.random.randn(30, 2)
    seq3 = np.random.randn(40, 2)

    # Targets: for each input, we want to predict the next 10 steps of the 1st variable
    # (output_size=1, prediction_horizon=10)
    target1 = np.random.randn(10, 1)
    target2 = np.random.randn(10, 1)
    target3 = np.random.randn(10, 1)

    samples = [(seq1, target1), (seq2, target2), (seq3, target3)]
    dataset = TimeSeriesDataset(samples)

    # DataLoader with padding
    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=pad_collate)

    # Model
    model = LSTMPredictor(
        input_size=2,
        hidden_size=16,
        output_size=1,
        prediction_horizon=10,
        num_series_layers=2,
        num_parallel=3,
        parallel_combine='concat',
        dropout=0.2,
        batch_first=True
    )

    # Test forward
    for x_pad, y_pad, x_len, y_len in loader:
        print("Padded inputs shape:", x_pad.shape)   # (batch, max_seq_len, 2)
        print("Padded targets shape:", y_pad.shape)  # (batch, max_target_len, 1)

        # Full forward
        preds, hidden = model(x_pad)
        print("Predictions (full):", preds.shape)    # (batch, 10, 1)

        # Forward with truncated BPTT (simulation)
        # We need to initialize the hidden state and pass truncate_length
        batch_size = x_pad.size(0)
        hidden = model.init_hidden(batch_size, x_pad.device)
        preds_trunc, hidden_trunc = model(x_pad, hidden=hidden, truncate_length=20)
        print("Predictions (truncated):", preds_trunc.shape)
        break