import torch
import torch.nn as nn
import torch.nn.functional as F


class BlockDiagonal(nn.Module):
    """
    Finally, not used in the current xLSTM implementation, but could be useful for efficient multi-head linear layers.

    Splits the input features into num_blocks groups and applies a separate linear layer to each group.
    The outputs are concatenated along the feature dimension.
    Equivalent to a block-diagonal weight matrix.
    """
    def __init__(
            self, 
            in_features: int, 
            out_features: int, 
            num_blocks: int, 
            bias: bool = True
        ) -> None:
        super().__init__()
        assert out_features % num_blocks == 0, "out_features must be divisible by num_blocks"
        self.in_features = in_features
        self.out_features = out_features
        self.num_blocks = num_blocks
        block_out = out_features // num_blocks
        self.blocks = nn.ModuleList([
            nn.Linear(in_features, block_out, bias=bias) for _ in range(num_blocks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (..., in_features)
        outputs = [block(x) for block in self.blocks]
        return torch.cat(outputs, dim=-1)


class sLSTMCell(nn.Module):
    """
    sLSTM cell with scalar memory, exponential gates, and stabilizer state.
    Implements equations (8)-(15) from the xLSTM paper.

    Here for simplicity we implement a non-parallelized version, so we're using standars Linear Layer instead of our DiagonalBlock Layer.
    """
    def __init__(
            self, 
            input_size: int, 
            hidden_size: int, 
            num_heads: int = 1
        ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"

        # For simplicity, we use standard linear layers for all gates.
        self.wz = nn.Linear(input_size, hidden_size, bias=False)
        self.rz = nn.Linear(hidden_size, hidden_size, bias=False)
        self.wi = nn.Linear(input_size, hidden_size, bias=False)
        self.ri = nn.Linear(hidden_size, hidden_size, bias=False)
        self.wf = nn.Linear(input_size, hidden_size, bias=False)
        self.rf = nn.Linear(hidden_size, hidden_size, bias=False)
        self.wo = nn.Linear(input_size, hidden_size, bias=False)
        self.ro = nn.Linear(hidden_size, hidden_size, bias=False)

        # Biais
        self.bz = nn.Parameter(torch.zeros(hidden_size))
        self.bi = nn.Parameter(torch.zeros(hidden_size))
        self.bf = nn.Parameter(torch.zeros(hidden_size))
        self.bo = nn.Parameter(torch.zeros(hidden_size))

        # Activation functions
        self.activation_z = nn.Tanh()
        self.activation_o = nn.Sigmoid()

    def forward(
            self, 
            x_t: torch.Tensor, 
            h_prev: torch.Tensor, 
            c_prev: torch.Tensor, 
            n_prev: torch.Tensor, 
            m_prev: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x_t: (batch, input_size)       input at time t
            h_prev: (batch, hidden_size)   hidden state
            c_prev: (batch, hidden_size)   cell state
            n_prev: (batch, hidden_size)   normalizer state
            m_prev: (batch, hidden_size)   stabilizer state
        Returns:
            h_t, c_t, n_t, m_t 
        """
        # Compute pre-activations (biases included in linear layers)
        z_tilde = self.wz(x_t) + self.rz(h_prev) + self.bz
        i_tilde = self.wi(x_t) + self.ri(h_prev) + self.bi
        f_tilde = self.wf(x_t) + self.rf(h_prev) + self.bf
        o_tilde = self.wo(x_t) + self.ro(h_prev) + self.bo

        # Gates with exponential and sigmoid
        z_t = self.activation_z(z_tilde)
        i_t = torch.exp(i_tilde)           # input gate (exponential)
        f_t = torch.exp(f_tilde)           # forget gate (exponential, as per paper for revision capability)
        o_t = self.activation_o(o_tilde)   # output gate (sigmoid)

        # Stabilizer state (log domain)
        log_i = i_tilde                     # log(i_t) because i_t = exp(i_tilde)
        log_f = f_tilde                     # log(f_t) because f_t = exp(f_tilde)
        m_t = torch.max(log_f + m_prev, log_i)
        i_prime = torch.exp(log_i - m_t)
        f_prime = torch.exp(log_f + m_prev - m_t)

        # Update cell and normalizer states
        c_t = f_prime * c_prev + i_prime * z_t
        n_t = f_prime * n_prev + i_prime

        # Hidden state
        h_tilde = c_t / (n_t + 1e-8)        # avoid division by zero
        h_t = o_t * h_tilde

        return h_t, c_t, n_t, m_t


class mLSTMCell(nn.Module):
    """
    mLSTM cell with matrix memory and covariance update.
    For simplicity, we implement a sequential version (non‑parallelized).
    The paper describes a fully parallelizable version, but for short sequences
    a loop is acceptable. Here our sequence length is 11, so we can afford the loop for clarity.
    """
    def __init__(
            self, 
            input_size: int, 
            hidden_size: int, 
            head_dim: int = 64
        ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        # In mLSTM, we typically have q, k, v projections per head.
        self.wq = nn.Linear(input_size, hidden_size, bias=False)
        self.wk = nn.Linear(input_size, hidden_size, bias=False)
        self.wv = nn.Linear(input_size, hidden_size, bias=False)
        self.wo = nn.Linear(input_size, hidden_size, bias=False)
        # Gates (input, forget, output) – using linear layers
        self.wi = nn.Linear(input_size, hidden_size, bias=False)
        self.wf = nn.Linear(input_size, hidden_size, bias=False)
        # Output gate also depends on previous hidden?
        self.wo_gate = nn.Linear(input_size, hidden_size, bias=False)

        # Biases
        self.bq = nn.Parameter(torch.zeros(hidden_size))
        self.bk = nn.Parameter(torch.zeros(hidden_size))
        self.bv = nn.Parameter(torch.zeros(hidden_size))
        self.bi = nn.Parameter(torch.zeros(hidden_size))
        self.bf = nn.Parameter(torch.zeros(hidden_size))
        self.bo = nn.Parameter(torch.zeros(hidden_size))
        self.bog = nn.Parameter(torch.zeros(hidden_size))  # for output gate

        # Activation
        self.activation_qk = nn.Tanh()   # or identity? Usually tanh on q/k? Paper doesn't specify.
        self.activation_v = nn.Tanh()
        self.activation_o = nn.Sigmoid()

    def forward(
            self, 
            x_t: torch.Tensor, 
            c_prev: torch.Tensor, 
            n_prev: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x_t: (batch, input_size)                    input at time t
            c_prev: (batch, hidden_size, hidden_size)   matrix memory
            n_prev: (batch, hidden_size)                normalizer
        Returns:
            h_t, c_t, n_t
        """
        batch = x_t.size(0)

        # Compute queries, keys, values
        q_t = self.activation_qk(self.wq(x_t) + self.bq)   # (batch, hidden_size)
        k_t = self.activation_qk(self.wk(x_t) + self.bk)
        v_t = self.activation_v(self.wv(x_t) + self.bv)

        # Input and forget gates (exponential)
        i_tilde = self.wi(x_t) + self.bi
        f_tilde = self.wf(x_t) + self.bf
        i_t = torch.exp(i_tilde)        # input gate
        f_t = torch.exp(f_tilde)        # forget gate

        # Update matrix memory and normalizer
        # c_t = f_t * c_prev + i_t * outer(v_t, k_t)
        # We need to add a dimension for outer product: v: (batch, d) -> (batch, d, 1); k: (batch, 1, d)
        v_outer = v_t.unsqueeze(-1) @ k_t.unsqueeze(-2)   # (batch, d, d)
        c_t = f_t.unsqueeze(-1) * c_prev + i_t.unsqueeze(-1) * v_outer
        # n_t = f_t * n_prev + i_t * k_t
        n_t = f_t * n_prev + i_t * k_t

        # Output gate
        o_tilde = self.wo_gate(x_t) + self.bog
        o_t = self.activation_o(o_tilde)

        # Compute output: h_t = o_t * (C_t @ q_t) / max(|n_t^T q_t|, 1)
        Cq = torch.einsum('bd,bdh->bh', q_t, c_t)          # (batch, d)
        nTq = torch.einsum('bd,bd->b', n_t, q_t).unsqueeze(-1)  # (batch, 1)
        denom = torch.max(torch.abs(nTq), torch.ones_like(nTq))
        h_tilde = Cq / denom
        h_t = o_t * h_tilde

        return h_t, c_t, n_t


class xLSTMBlock(nn.Module):
    """
    A residual block containing either an sLSTM or mLSTM cell.
    Pre-norm architecture: LayerNorm -> Cell -> Residual.
    """
    def __init__(
            self, 
            cell_type: str, 
            input_size: int, 
            hidden_size: int, 
            num_heads: int = 1, 
            head_dim: int = 64
        ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(input_size)
        if cell_type == 's':
            self.cell = sLSTMCell(input_size, hidden_size, num_heads)
            self.cell_type = 's'
        elif cell_type == 'm':
            self.cell = mLSTMCell(input_size, hidden_size, head_dim)
            self.cell_type = 'm'
        else:
            raise ValueError("cell_type must be 's' or 'm'")
        
        # Projection layer for residual connection if input_size != hidden_size
        if input_size != hidden_size:
            self.proj = nn.Linear(input_size, hidden_size)
        else:
            self.proj = torch.nn.Identity()

    def forward(self, x: torch.Tensor, states: tuple | None = None) -> tuple[torch.Tensor, tuple]:
        """
        Args:
            x: (batch, seq_len, input_size)
            states: tuple of initial states for the cell (optional)
        Returns:
            out: (batch, seq_len, input_size)
            states: final states after processing the sequence
        """
        batch, seq_len, _ = x.shape
        residual = x
        x = self.norm(x)

        # Initialize states if not provided
        if states is None:
            if self.cell_type == 's':   # sLSTM
                h = torch.zeros(batch, self.cell.hidden_size, device=x.device)
                c = torch.zeros(batch, self.cell.hidden_size, device=x.device)
                n = torch.zeros(batch, self.cell.hidden_size, device=x.device)
                m = torch.zeros(batch, self.cell.hidden_size, device=x.device)
                states = (h, c, n, m)
            else:  # mLSTM
                c = torch.zeros(batch, self.cell.hidden_size, self.cell.hidden_size, device=x.device)
                n = torch.zeros(batch, self.cell.hidden_size, device=x.device)
                states = (c, n)

        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]
            if self.cell_type == 's':   # sLSTM
                h, c, n, m = states
                h_t, c_t, n_t, m_t = self.cell(x_t, h, c, n, m)
                states = (h_t, c_t, n_t, m_t)
                outputs.append(h_t.unsqueeze(1))
            else:  # mLSTM
                c, n = states
                h_t, c_t, n_t = self.cell(x_t, c, n)
                states = (c_t, n_t)
                outputs.append(h_t.unsqueeze(1))

        # Stack outputs along time dimension
        out_seq = torch.cat(outputs, dim=1)  # (batch, seq_len, hidden_size)
        
        # Residual connection
        out = out_seq + self.proj(residual)
        return out, states


class xLSTM(nn.Module):
    """
    xLSTM architecture: stacks multiple xLSTM blocks (sLSTM or mLSTM) with residual connections.
    Includes input projection to hidden dimension and output projection for 4-step prediction.
    """
    def __init__(
            self, 
            input_size: int, 
            hidden_size: int, 
            num_blocks: int, 
            block_types: list, 
            num_heads: int = 1, 
            head_dim: int = 64,
            prediction_steps: int = 1
            ) -> None:
        """
        Thanks to the "prediction_steps" argument, this architecture can be used for both 1-step prediction (next step) and multi-step prediction (next 4 steps) by adjusting the output projection layer accordingly.
        However, I recommmend using a single step prediction for the architecture to be more versatile, and if needed, generate more autoregressively for multi-step prediction.

        Args:
            input_size: number of input features (6 for aircraft data)
            hidden_size: dimension of hidden states (must be same for all blocks)
            num_blocks: number of xLSTM blocks (length of block_types)
            block_types: list of strings, each 's' or 'm', length = num_blocks
            num_heads: number of heads for sLSTM (ignored for mLSTM if using single head)
            head_dim: head dimension for mLSTM (ignored for sLSTM)
            prediction_steps: number of steps to predict
        """
        super().__init__()
        assert len(block_types) == num_blocks
        self.hidden_size = hidden_size
        self.prediction_steps = prediction_steps

        # Input projection from input_size to hidden_size
        self.input_proj = nn.Linear(input_size, hidden_size)

        # Stack of xLSTM blocks
        self.blocks = nn.ModuleList()
        for cell_type in block_types:
            block = xLSTMBlock(cell_type, hidden_size, hidden_size, num_heads, head_dim)
            self.blocks.append(block)

        # Output projection: from hidden_size to prediction_steps * input_size
        self.output_proj = nn.Linear(hidden_size, prediction_steps * input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)   with seq_len=11
        Returns:
            pred: (batch, prediction_steps, input_size)      prediction for next prediction_steps steps
        """
        batch, seq_len, _ = x.shape

        # Project input to hidden dimension
        h = self.input_proj(x)  # (batch, seq_len, hidden_size)

        # Initialize a list to store states for each block
        block_states = [None] * len(self.blocks)

        # Pass through each xLSTM block sequentially
        for i, block in enumerate(self.blocks):
            # Each block processes the current sequence and updates its own states
            h, block_states[i] = block(h, block_states[i])
            # h now has shape (batch, seq_len, hidden_size) for the next block

        # Take the last time step's hidden state from the final block
        last_hidden = h[:, -1, :]  # (batch, hidden_size)

        # Project to prediction_steps * input_size and reshape to (batch, prediction_steps, input_size)
        out = self.output_proj(last_hidden)  # (batch, prediction_steps * input_size)
        pred = out.view(batch, self.prediction_steps, -1)        # (batch, prediction_steps, input_size)

        return pred


class TrajectoryMSELoss(nn.Module):
    """
    Simple MSE loss between predicted and true next prediction_steps steps.
    The MSE can be averaged or not averaged on the batch dimension, for simple training or to give more weight to the trajectory prediction quality.
    """
    def __init__(self, batch_average: bool = False) -> None:
        super().__init__()
        self.batch_average = batch_average
        self.mse = nn.MSELoss(reduction='none')

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (batch, prediction_steps, input_size)
            target: (batch, prediction_steps, input_size)
        Returns:
            loss: scalar if batch_average=True, else (batch,) with MSE per sample
        """
        # Element-wise loss
        loss_per_element = self.mse(pred, target)  # (batch, pred_steps, input_size)
        # Average over time and feature dimensions -> per-sample loss
        loss_per_sample = loss_per_element.mean(dim=(1, 2))  # (batch,)
        if self.batch_average:
            return loss_per_sample.mean()  # scalar
        else:
            return loss_per_sample  # (batch,)


# -------------------- Example Usage --------------------
if __name__ == "__main__":
    # Hyperparameters
    input_size = 6
    hidden_size = 128
    num_blocks = 4
    block_types = ['s', 'm', 's', 'm']   # alternating sLSTM and mLSTM
    num_heads = 4                         # for sLSTM heads
    head_dim = 32                          # for mLSTM head dimension
    prediction_steps = 1                   # predict next 1 step

    model = xLSTM(input_size, hidden_size, num_blocks, block_types, num_heads, head_dim, prediction_steps)

    # Create a linear trajectory with constants acceleration for testing
    batch = 8

    # Create 8 variant of a tensor of shape (seq_len=12, input_size=6) with a linear 3D trajectory for the 3 first dimensions and a constant acceleration for the 3 remaining dimensions + some noise.
    # The full tensor should be size (8, 12, 6), and we will use the first 11 steps as input and the last step as target for next step prediction.
    trajectories = []
    for i in range(batch):
        # Random initial position, velocity, and acceleration
        pos0 = torch.randn(3) * 10
        vel0 = torch.randn(3) * 2
        acc = torch.randn(3) * 0.5
        traj = []
        for t in range(12):
            pos = pos0 + vel0 * t + 0.5 * acc * t**2
            noise = torch.randn(6) * 0.1
            traj.append(torch.cat([pos, acc]) + noise)
        trajectories.append(torch.stack(traj))
    trajectories = torch.stack(trajectories)  # (batch, seq_len=12, input_size=6)

    x = trajectories[:, :11, :]         # (batch, seq_len=11, input_size=6)
    target = trajectories[:, 11:, :]    # (batch, prediction_steps=1, input_size=6)

    # Forward pass
    pred = model(x)
    print("Prediction shape:", pred.shape)  # expected (batch, prediction_steps, input_size) = (8, 1, 6)

    # Loss
    criterion = TrajectoryMSELoss(batch_average=False)
    loss = criterion(pred, target)
    print("Loss:", loss)