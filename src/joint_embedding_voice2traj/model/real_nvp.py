import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Optional


class ConditionerMLP(nn.Module):
    """
    MLP that outputs the scale (s) and shift (t) parameters for an affine coupling layer.
    
    Takes the conditioned part of the vector and outputs parameters for the transformed part.
    Note that there is only one conditioner network per coupling layer, and it is shared for both forward and inverse transformations.
    Moreover, s an t networks ate sharing all layers except the final output layer, which produces both s and t together.
        This method is commonly used in RealNVP implementations to reduce the number of parameters, without sacrificing expressiveness.

    About the use of tanh: If use_tanh is True, the scale parameters are clamped using a tanh function to prevent extreme scaling,
        which can help stabilize training. The scale_factor and shift_factor allow for learnable scaling and shifting of the tanh output,
        giving the model flexibility in how it constrains the scales.
    
    Args:
        cond_dim (int): Dimension of the conditioned part (mask=1)
        trans_dim (int): Dimension of the transformed part (mask=0)
        hidden_dims (List[int]): List of hidden layer dimensions
        use_tanh (bool): If True, scale is computed as tanh(net_output) * learnt_scale_factor + learnt_shift_factor
        scale_factor (float): Factor for tanh clamping
        shift_factor (float): Shift for tanh clamping
    """
    def __init__(
            self, 
            cond_dim: int, 
            trans_dim: int, 
            hidden_dims: List[int] = [256, 256], 
            use_tanh: bool = True, 
            scale_factor: float = 1.0, 
            shift_factor: float = 0.0,
        ) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.trans_dim = trans_dim
        self.use_tanh = use_tanh
        
        # Build MLP
        layers = []
        prev_dim = cond_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.SELU()
            ])
            prev_dim = h_dim
        # Output: 2 * trans_dim (concatenated s and t)
        layers.append(nn.Linear(prev_dim, 2 * trans_dim))
        
        self.net = nn.Sequential(*layers)
        
        if use_tanh:
            self.scale_factor = nn.Parameter(torch.tensor(scale_factor, dtype=torch.float32), requires_grad=True)
            self.shift_factor = nn.Parameter(torch.tensor(shift_factor, dtype=torch.float32), requires_grad=True)
    
    def forward(self, x_cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_cond: Conditioned part of the input, shape (batch_size, cond_dim)
        
        Returns:
            s: Scale parameters, shape (batch_size, trans_dim)
            t: Shift parameters, shape (batch_size, trans_dim)
        """
        out = self.net(x_cond)  # (batch_size, 2 * trans_dim)
        s, t = out.chunk(2, dim=1)
        
        if self.use_tanh:
            s = self.scale_factor * torch.tanh(s) + self.shift_factor
        
        return s, t


class AffineCoupling1D(nn.Module):
    """
    Affine coupling layer for 1D vectors.
    
    Splits the input according to a binary mask and applies:
        y_trans = x_trans * exp(s(x_cond)) + t(x_cond)
    
    The mask determines which dimensions are conditioned (mask=1) and
    which are transformed (mask=0).
    
    Args:
        in_dim (int): Total input dimension
        mask (torch.Tensor): Binary mask of shape (in_dim,) where 1 = conditioned, 0 = transformed
        hidden_dims (List[int]): Hidden dimensions for the conditioner network
        use_tanh (bool): Whether to clamp scale with tanh
        scale_factor (float): Factor for tanh clamping
        shift_factor (float): Shift for tanh clamping
    """
    def __init__(
            self, 
            in_dim: int, 
            mask: torch.Tensor, 
            hidden_dims: List[int] = [256, 256],
            use_tanh: bool = True, 
            scale_factor: float = 1.0, 
            shift_factor: float = 0.0,
            ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.register_buffer('mask', mask.float())  # Shape: (in_dim,)
        
        self.cond_dim = int(mask.sum().item())
        self.trans_dim = in_dim - self.cond_dim
        
        # Conditioner network
        self.conditioner = ConditionerMLP(
            cond_dim=self.cond_dim,
            trans_dim=self.trans_dim,
            hidden_dims=hidden_dims,
            use_tanh=use_tanh,
            scale_factor=scale_factor,
            shift_factor=shift_factor
        )
    
    def forward(self, x: torch.Tensor, reverse: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through the coupling layer.

        If reverse=False, applies the forward transformation (data -> latent).
            And returns the log-determinant of the Jacobian for the forward transformation,
            which is needed for training with maximum likelihood.
        If reverse=True, applies the inverse transformation (latent -> data).
        
        Args:
            x: Input tensor of shape (batch_size, in_dim)
            reverse: If True, apply inverse transformation
            
        Returns:
            y: Transformed tensor of shape (batch_size, in_dim)
            log_det: Log-determinant of Jacobian (None if reverse=True)
        """
        batch_size = x.shape[0]
        
        # Split input according to mask
        x_cond = x[:, self.mask == 1]   # Part that remains unchanged (conditioned)
        x_trans = x[:, self.mask == 0]  # Part to be transformed
        
        # Get scale and shift from conditioner
        s, t = self.conditioner(x_cond)  # Both: (batch_size, trans_dim)
        
        if not reverse:
            # Forward: y_trans = x_trans * exp(s) + t
            y_trans = x_trans * torch.exp(s) + t
            
            # Reconstruct full vector
            y = torch.empty_like(x)
            y[:, self.mask == 1] = x_cond
            y[:, self.mask == 0] = y_trans
            
            # Log-determinant: sum(s) over transformed dimensions (see maths)
            log_det = s.sum(dim=1)  # (batch_size,)
            
            return y, log_det
        else:
            # Inverse: x_trans = (y_trans - t) * exp(-s)
            # Here x is actually the output from previous layer (I call it y)
            y_trans = x_trans
            x_trans_rev = (y_trans - t) * torch.exp(-s)
            
            x_rev = torch.empty_like(x)
            x_rev[:, self.mask == 1] = x_cond
            x_rev[:, self.mask == 0] = x_trans_rev
            
            return x_rev, None  # No log_det needed for inverse
    
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """Apply inverse transformation."""
        return self.forward(y, reverse=True)[0]


class ActNorm1D(nn.Module):
    """
    Activation Normalization for 1D vectors (from Glow - Generative Flow).
    
    Learns per-dimension scale and bias, initialized from the first batch of data
    to give zero mean and unit variance.
    
    Args:
        in_dim (int): Input dimension
    """
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.log_scale = nn.Parameter(torch.zeros(1, in_dim))
        self.bias = nn.Parameter(torch.zeros(1, in_dim))
        self.initialized = False
    
    def forward(self, x: torch.Tensor, reverse: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Input tensor of shape (batch_size, in_dim)
            reverse: If True, apply inverse transformation
            
        Returns:
            y: Normalized tensor
            log_det: Log-determinant (sum of log_scale) if forward, None if reverse
        """
        if not self.initialized:
            with torch.no_grad():
                # Initialize using first batch
                mean = x.mean(dim=0, keepdim=True)  # (1, in_dim)
                std = x.std(dim=0, keepdim=True) + 1e-6  # (1, in_dim)
                self.bias.data = -mean
                self.log_scale.data = -torch.log(std)
                self.initialized = True
        
        if not reverse:
            # Forward: y = (x + bias) * exp(log_scale)
            y = (x + self.bias) * torch.exp(self.log_scale)
            log_det = self.log_scale.sum() * torch.ones(x.shape[0], device=x.device)
            return y, log_det
        else:
            # Inverse: x = y * exp(-log_scale) - bias
            y = x * torch.exp(-self.log_scale) - self.bias
            return y, None
    
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """Apply inverse transformation."""
        return self.forward(y, reverse=True)[0]


class RealNVP1D(nn.Module):
    """
    RealNVP model for learning bijective mappings between paired 1D vectors.

    It is better if max(dim_a, dim_b) is divisible by 2, to allow for equal splits in the coupling layers.
    
    The model can handle different input/output dimensions by padding the smaller space.
    It is trained with a bijective reconstruction loss (cycle consistency).
    
    Args:
        dim_a (int): Dimension of space A (e.g., encoded representations)
        dim_b (int): Dimension of space B (e.g., joint embedding space)
        n_blocks (int): Number of coupling layers (should be even for alternating masks)
        hidden_dims (List[int]): Hidden dimensions for conditioner networks
        use_actnorm (bool): Whether to insert ActNorm after each coupling layer
        use_tanh (bool): Whether to use tanh clamping on scales
        scale_factor (float): Factor for tanh clamping
        shift_factor (float): Shift for tanh clamping
        padding_side (str): 'right' or 'left' - where to add padding dimensions
    """
    def __init__(
            self, 
            dim_a: int, 
            dim_b: int, 
            n_blocks: int = 8, 
            hidden_dims: List[int] = [256, 256],
            use_actnorm: bool = True, 
            use_tanh: bool = True,
            scale_factor: float = 1.0, 
            shift_factor: float = 0.0,
            padding_side: str = 'right'
        ) -> None:
        super().__init__()
        self.dim_a = dim_a
        self.dim_b = dim_b
        self.model_dim = max(dim_a, dim_b)  # Working dimension after padding
        self.padding_side = padding_side
        
        # Padding amount for each space
        self.pad_a = self.model_dim - dim_a
        self.pad_b = self.model_dim - dim_b
        
        if self.pad_a < 0 or self.pad_b < 0:
            raise ValueError("Padding dimensions cannot be negative")
        
        # Create alternating masks (split in half)
        half = self.model_dim // 2
        mask_A = torch.cat([torch.ones(half), torch.zeros(self.model_dim - half)])  # First half conditioned
        mask_B = 1 - mask_A  # Second half conditioned
        
        # Build flow layers
        assert n_blocks % 2 == 0, "Number of blocks should be even for alternating masks"
        self.layers = nn.ModuleList()
        for i in range(n_blocks):
            # Alternate masks
            mask = mask_A if i % 2 == 0 else mask_B
            
            # Add affine coupling layer
            self.layers.append(AffineCoupling1D(
                in_dim=self.model_dim,
                mask=mask,
                hidden_dims=hidden_dims,
                use_tanh=use_tanh,
                scale_factor=scale_factor,
                shift_factor=shift_factor
            ))
            
            # Add ActNorm if requested EXCEPT after the last block
            if use_actnorm and i != n_blocks-1:
                self.layers.append(ActNorm1D(self.model_dim))
    
    def _pad(
            self, 
            x: torch.Tensor, 
            pad_amount: int
        ) -> torch.Tensor:
        """
        Pad input tensor to target dimension.
        
        Args:
            x: Input tensor of shape (batch_size, current_dim)
            pad_amount: Amount of padding needed
        
        Returns:
            Padded tensor of shape (batch_size, current_dim + pad_amount)
        """
        if pad_amount == 0:
            return x
        
        batch_size = x.shape[0]
        pad_tensor = torch.zeros(batch_size, pad_amount, device=x.device)
        
        if self.padding_side == 'right':
            return torch.cat([x, pad_tensor], dim=1)
        else:  # left padding
            return torch.cat([pad_tensor, x], dim=1)
    
    def _unpad(
            self, 
            x: torch.Tensor, 
            pad_amount: int
        ) -> torch.Tensor:
        """
        Remove padding from tensor.
        
        Args:
            x: Padded tensor of shape (batch_size, model_dim)
            pad_amount: Amount of padding that was added
        
        Returns:
            Unpadded tensor of shape (batch_size, model_dim - pad_amount)
        """
        if pad_amount == 0:
            return x
        
        if self.padding_side == 'right':
            return x[:, :-pad_amount]
        else:  # left padding
            return x[:, pad_amount:]
    
    def forward_a_to_b(self, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Map from space A to space B.
        
        Args:
            a: Tensor from space A, shape (batch_size, dim_a)
        
        Returns:
            b_pred: Predicted tensor in space B, shape (batch_size, dim_b)
            log_det: Log-determinant of the transformation (optional, can be ignored for training)
        """
        # Pad input to model dimension
        a_pad = self._pad(a, self.pad_a)
        
        # Forward through flow (data -> latent)
        z = a_pad
        log_det_total = torch.zeros(a.shape[0], device=a.device)
        
        for block in self.layers:
            z, log_det = block(z, reverse=False)
            log_det_total += log_det
        
        # Unpad to space B dimension
        b_pred = self._unpad(z, self.pad_b)
        
        return b_pred, log_det_total
    
    def forward_b_to_a(self, b: torch.Tensor) -> torch.Tensor:
        """
        Map from space B to space A (inverse direction).
        
        Args:
            b: Tensor from space B, shape (batch_size, dim_b)
        
        Returns:
            a_pred: Reconstructed tensor in space A, shape (batch_size, dim_a)
        """
        # Pad input to model dimension
        b_pad = self._pad(b, self.pad_b)
        
        # Inverse through flow (latent -> data)
        z = b_pad
        for block in reversed(self.layers):
            z, _ = block(z, reverse=True)
        
        # Unpad to space A dimension
        a_pred = self._unpad(z, self.pad_a)
        
        return a_pred
    
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for training with paired data.
        
        Args:
            a: Batch from space A, shape (batch_size, dim_a)
            b: Batch from space B, shape (batch_size, dim_b)
        
        Returns:
            b_pred: Prediction in space B
            a_pred: Reconstruction in space A
            log_det: Log-determinant (optional)
        """
        b_pred, log_det = self.forward_a_to_b(a)
        a_pred = self.forward_b_to_a(b)
        
        return b_pred, a_pred, log_det


class BijectiveReconstructionLoss(nn.Module):
    """
    Loss function for training RealNVP with paired data.
    Is batch-wise
    
    Combines forward and backward reconstruction errors with cycle consistency.
    Padding dimensions are automatically ignored in the loss computation.

    We assemble the loss as a weighted sum of the forward and backward losses, where:
        lambda_forward and lambda_backward are both equal to 1/2 by default, giving equal importance to both directions.
    
    Args:
        dim_a (int): Dimension of space A
        dim_b (int): Dimension of space B
        lambda_forward (float): Weight for forward loss (A -> B)
        lambda_backward (float): Weight for backward loss (B -> A)
        loss_type (str): 'mse' or 'l1'
    """
    def __init__(
            self, 
            dim_a: int, 
            dim_b: int, 
            lambda_forward: float = 0.5, 
            lambda_backward: float = 0.5,
            loss_type: str = 'mse',
        ) -> None:
        super().__init__()
        self.dim_a = dim_a
        self.dim_b = dim_b
        self.lambda_forward = lambda_forward
        self.lambda_backward = lambda_backward
        
        if loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_type == 'l1':
            self.criterion = nn.L1Loss()
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(
            self, 
            b_pred: torch.Tensor, a_pred: torch.Tensor, 
            b_target: torch.Tensor, a_target: torch.Tensor,
        ) -> torch.Tensor:
        """
        Args:
            b_pred: Predicted B vectors, shape (batch_size, dim_b)
            b_target: Target B vectors, shape (batch_size, dim_b)
            a_pred: Predicted A vectors, shape (batch_size, dim_a)
            a_target: Target A vectors, shape (batch_size, dim_a)
        
        Returns:
            loss: Scalar loss value
        """
        loss_forward = self.criterion(b_pred, b_target)
        loss_backward = self.criterion(a_pred, a_target)
        
        total_loss = self.lambda_forward * loss_forward + self.lambda_backward * loss_backward
        
        return total_loss


class GaussianPriorLoss(nn.Module):
    """
    Optional loss to encourage the latent space (after forward transformation) to follow a standard Gaussian distribution.
    Is batch-wise and can be added to the BijectiveReconstructionLoss with a weighting factor.
    
    This can help regularize the model and improve generalization, and can be useful if we want to sample from the latent space.
    
    Args:
        model_dim (int): Dimension of the model (after padding)
    """
    def __init__(self, model_dim: int) -> None:
        super().__init__()
        self.model_dim = model_dim
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute negative log-likelihood of z under standard Gaussian.
        
        Args:
            z: Latent vectors after forward transformation, shape (batch_size, model_dim)
        
        Returns:
            nll: Negative log-likelihood scalar
        """
        # Standard Gaussian NLL: 0.5 * sum(z^2 + log(2*pi))
        nll = 0.5 * (z.pow(2).sum(dim=1) + self.model_dim * np.log(2 * np.pi)).mean()
        return nll


class DirectionalRealNVP(nn.Module):
    """
    Wrapper around RealNVP1D that always keeps zero-padding on the OUTPUT side
    of the coupling layers, regardless of which space (joint or embedding) is larger.

    Construction rule (automatically applied):
        dim_a = max(joint_dim, emb_dim)   ← larger space → input is fully informative
        dim_b = min(joint_dim, emb_dim)   ← smaller space → zero-padded only in output

    This covers all three ordering cases:
        joint > emb   (e.g. 2048 > 1280): dim_a=joint, dim_b=emb  (joint_is_a=True)
        joint < emb   (e.g. 1100 < 1280): dim_a=emb,   dim_b=joint (joint_is_a=False)
        emb_a < joint < emb_b             each modality handled independently

    External API is always the same regardless of which dim is larger:
        emb_to_joint(emb)           emb (emb_dim)   → joint (joint_dim)
        joint_to_emb(joint)         joint (joint_dim) → emb (emb_dim)
        forward(joint, emb)    →    (emb_pred, joint_pred, log_det)

    Args:
        joint_dim: Dimension of the joint embedding space.
        emb_dim:   Dimension of the raw modality embedding space.
        **nvp_kwargs: Forwarded verbatim to RealNVP1D (n_blocks, hidden_dims, …)
    """

    def __init__(self, joint_dim: int, emb_dim: int, **nvp_kwargs) -> None:
        super().__init__()
        self.joint_dim  = joint_dim
        self.emb_dim    = emb_dim
        # joint_is_a=True  → a=joint (large), b=emb   (small) → pad_a=0, pad_b>0
        # joint_is_a=False → a=emb   (large), b=joint (small) → pad_a=0, pad_b>0
        self.joint_is_a: bool = joint_dim >= emb_dim
        dim_a = joint_dim if self.joint_is_a else emb_dim
        dim_b = emb_dim   if self.joint_is_a else joint_dim
        self.nvp = RealNVP1D(dim_a=dim_a, dim_b=dim_b, **nvp_kwargs)

    # ------------------------------------------------------------------
    # Semantic helpers
    # ------------------------------------------------------------------

    def emb_to_joint(self, emb: torch.Tensor) -> torch.Tensor:
        """emb (emb_dim) → joint (joint_dim).  Inference / cross-modal direction."""
        if self.joint_is_a:
            return self.nvp.forward_b_to_a(emb)      # b→a : emb→joint
        else:
            return self.nvp.forward_a_to_b(emb)[0]   # a→b : emb→joint

    def joint_to_emb(self, joint: torch.Tensor) -> torch.Tensor:
        """joint (joint_dim) → emb (emb_dim).  Generation direction."""
        if self.joint_is_a:
            return self.nvp.forward_a_to_b(joint)[0]  # a→b : joint→emb
        else:
            return self.nvp.forward_b_to_a(joint)     # b→a : joint→emb

    # ------------------------------------------------------------------
    # Training forward: always (joint, emb) → (emb_pred, joint_pred, log_det)
    # ------------------------------------------------------------------

    def forward(
        self,
        joint: torch.Tensor,
        emb:   torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes both reconstruction directions simultaneously (efficient: each
        direction is only one flow pass).

        Args:
            joint : (batch, joint_dim)
            emb   : (batch, emb_dim)

        Returns:
            emb_pred   : (batch, emb_dim)   — predicted emb  from joint (generation)
            joint_pred : (batch, joint_dim) — predicted joint from emb  (inference)
            log_det    : (batch,) — log-det of the joint→emb direction
        """
        if self.joint_is_a:
            # nvp.forward(a=joint, b=emb) → (b_pred=emb_pred, a_pred=joint_pred, log_det)
            emb_pred, joint_pred, log_det = self.nvp(joint, emb)
        else:
            # nvp.forward(a=emb, b=joint) → (b_pred=joint_pred, a_pred=emb_pred, log_det)
            joint_pred, emb_pred, log_det = self.nvp(emb, joint)
        return emb_pred, joint_pred, log_det

    # ------------------------------------------------------------------
    # Informational properties
    # ------------------------------------------------------------------

    @property
    def model_dim(self) -> int:
        return self.nvp.model_dim

    @property
    def pad_emb(self) -> int:
        """Zero-padding added to the emb side (always the output of generation)."""
        return self.nvp.pad_b if self.joint_is_a else 0

    @property
    def pad_joint(self) -> int:
        """Zero-padding added to the joint side (0 when joint is the larger dim)."""
        return 0 if self.joint_is_a else self.nvp.pad_b

