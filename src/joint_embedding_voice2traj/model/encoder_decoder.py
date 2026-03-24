import torch
import torch.nn as nn
import torch.nn.functional as F


class Neral_Network(nn.Module):
    def __init__(
            self, 
            input_size: int, 
            hidden_sizes: list[int], 
            output_size: int,
            activation=nn.SELU(),       # SELU activation for better convergence with auto-normaliazation
        ) -> None:
        super().__init__()
        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(activation)
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)



class Encoder_Decoder(nn.Module):
    """
    Simple encoder-decoder architecture with configurable hidden layers.
    Goal: Trajectory prediction.
    Input: (batch_size, sequence_length, input_dim) -> Output: (batch_size, prediction_horizon, output_dim)
    Between encoder part and decoder part is the final goal trajectory representation embedding.
    
    Args:
        input_dim (int): Dimensionality of the input features by the sequence_length (e.g., 60 for 6 features (3D position + velocity) on 10 timesteps).
        hidden_enc (list[int]): List of hidden layer sizes for the encoder.
        representation_dim (int): Dimensionality of the trajectory representation embedding.
        hidden_dec (list[int]): List of hidden layer sizes for the decoder.
        output_dim (int): Dimensionality of the output features by the forecasting length (e.g., 24 for 6 features (3D position + velocity) on 4 timesteps).
        activation: Activation function to use in the hidden layers (default: SELU).

    Returns:
        torch.Tensor: Predicted future trajectory of shape (batch_size, prediction_horizon, feature_dim)
    """
    def __init__(
            self, 
            input_dim: int = 60, 
            hidden_enc: list[int] = [256, 512],
            representation_dim: int = 512,
            hidden_dec: list[int] = [512, 256],
            output_dim: int = 24, 
            activation=nn.SELU(), 
        ) -> None:
        super().__init__()
        self.encoder = Neral_Network(input_dim, hidden_enc, representation_dim, activation)
        self.decoder = Neral_Network(representation_dim, hidden_dec, output_dim, activation)

    def forward(self, x: torch.Tensor, representation_only: bool = False) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, input_dim)
            representation_only (bool): If True, return only the representation; otherwise, return the full output.

        Returns:
            torch.Tensor: Embedding of shape (batch_size, output_dim)
        """
        batch_size, _, feature_dim = x.size()
        x = x.view(batch_size, -1)  # flatten sequence dimension into feature dimension
        if representation_only:
            return self.encoder(x)
        else:
            return self.decoder(self.encoder(x)).view(batch_size, -1, feature_dim)  # reshape back to (batch_size, prediction_horizon, feature_dim)
        

class Encoder_Decoder_Loss(nn.Module):
    def __init__(self, encoder_decoder: Encoder_Decoder, loss_fn=nn.MSELoss(), kld_representation: bool = False, kld_weight: float = 0.1):
        super().__init__()
        self.encoder_decoder = encoder_decoder
        self.loss_fn = loss_fn
        self.kld_representation = kld_representation
        self.kld_weight = kld_weight

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        output = self.encoder_decoder(x)
        loss = self.loss_fn(output, target)
        if self.kld_representation:
            # Compute KLD divergence for the representation
            representation = self.encoder_decoder(x, representation_only=True)
            kld_loss = torch.distributions.kl_divergence(
                torch.distributions.Normal(representation.mean(), representation.std()),
                torch.distributions.Normal(torch.zeros_like(representation.mean()), torch.ones_like(representation.std()))
            ).sum()
            loss += self.kld_weight * kld_loss
        return loss