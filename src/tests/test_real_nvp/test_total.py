"""
Complete training and testing example for RealNVP1D model.
This script demonstrates the full workflow including model creation, training, and bijectivity testing.
"""

import torch
import torch.nn as nn
from joint_embedding_voice2traj.model.real_nvp import RealNVP1D, BijectiveReconstructionLoss



def main():
    # Parameters
    dim_a = 5
    dim_b = 8
    batch_size = 32
    n_epochs = 30
    
    # Create model
    print("Creating RealNVP1D model...")
    model = RealNVP1D(
        dim_a=dim_a,
        dim_b=dim_b,
        n_blocks=8,
        hidden_dims=[128, 128],
        use_actnorm=True,
        use_tanh=True,
        padding_side='right'
    )
    criterion = BijectiveReconstructionLoss(dim_a, dim_b, loss_type='mse')
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Create dummy data
    print("Creating dummy paired data...")
    a_data = torch.randn(1000, dim_a)
    W = torch.randn(dim_a, dim_b)
    b_data = torch.tanh(a_data @ W) * 2 + 0.1 * torch.randn(1000, dim_b)
    
    # Dataloader
    dataset = torch.utils.data.TensorDataset(a_data, b_data)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Training loop
    print("Starting training...")
    for epoch in range(n_epochs):
        epoch_loss = 0.0
        n_batches = 0
        
        for batch_a, batch_b in dataloader:
            b_pred, a_pred, log_det = model(batch_a, batch_b)
            loss = criterion(b_pred, a_pred, batch_b, batch_a)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        avg_loss = epoch_loss / n_batches
        print(f"Epoch {epoch+1}/{n_epochs}, Average Loss: {avg_loss:.6f}")
    
    print("Training completed!")
    
    # Test bijectivity
    print("\nTesting bijectivity...")
    test_a = a_data[:5]
    test_b = b_data[:5]
    
    with torch.no_grad():
        # A -> B -> A reconstruction
        b_from_a = model.forward_a_to_b(test_a)[0]
        a_reconstructed = model.forward_b_to_a(b_from_a)
        
        # B -> A -> B reconstruction
        a_from_b = model.forward_b_to_a(test_b)
        b_reconstructed = model.forward_a_to_b(a_from_b)[0]

        # B -> A -> B reconstruction but repadding indermediate A with 0s
        a_from_b_padded = model.forward_b_to_a(test_b)
        a_from_b_padded[:, :model.pad_a] = torch.zeros_like(a_from_b_padded[:, :model.pad_a])
        b_reconstructed_padded = model.forward_a_to_b(a_from_b_padded)[0]
    
    print("Original A vs A reconstructed from B (cycle A->B->A):")
    for i in range(min(3, len(test_a))):
        print(f"  Original A: {test_a[i].numpy()}")
        print(f"  Recon A:    {a_reconstructed[i].numpy()}")
        print(f"  MSE: {((test_a[i] - a_reconstructed[i])**2).mean().item():.6f}")
        print()
    
    print("Original B vs B reconstructed from A (cycle B->A->B):")
    for i in range(min(3, len(test_b))):
        print(f"  Original B: {test_b[i].numpy()}")
        print(f"  Recon B:    {b_reconstructed[i].numpy()}")
        print(f"  MSE: {((test_b[i] - b_reconstructed[i])**2).mean().item():.6f}")
        print()

    print("Original B vs B reconstructed from A with repadding (cycle B->A->B with repadding):")
    for i in range(min(3, len(test_b))):
        print(f"  Original B: {test_b[i].numpy()}")
        print(f"  Recon B:    {b_reconstructed_padded[i].numpy()}")
        print(f"  MSE: {((test_b[i] - b_reconstructed_padded[i])**2).mean().item():.6f}")
        print()

if __name__ == "__main__":
    main()
