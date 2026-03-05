"""
Unit tests for BijectiveReconstructionLoss and training loop.
Tests loss computation and training dynamics.
"""

import torch
import torch.nn as nn
from joint_embedding_voice2traj.model.real_nvp import (
    RealNVP1D,
    BijectiveReconstructionLoss,
)


def test_loss_computation():
    """Test BijectiveReconstructionLoss computation."""
    print("=" * 60)
    print("Testing BijectiveReconstructionLoss")
    print("=" * 60)
    
    dim_a, dim_b = 5, 8
    batch_size = 16
    
    criterion = BijectiveReconstructionLoss(dim_a, dim_b, loss_type='mse')
    
    # Create predictions and targets
    b_pred = torch.randn(batch_size, dim_b)
    b_target = torch.randn(batch_size, dim_b)
    a_pred = torch.randn(batch_size, dim_a)
    a_target = torch.randn(batch_size, dim_a)
    
    # Compute loss
    loss = criterion(b_pred, a_pred, b_target, a_target)
    
    assert loss.dim() == 0, "Loss should be a scalar"
    assert torch.isfinite(loss), "Loss should be finite"
    assert loss.item() > 0, "Loss should be positive"
    
    print(f"✓ Loss shape: {loss.shape} (scalar)")
    print(f"✓ Loss value: {loss.item():.6f}")
    print(f"✓ Loss is finite: {torch.isfinite(loss).item()}")
    print()


def test_loss_symmetry():
    """Test that loss respects lambda weights."""
    print("Testing BijectiveReconstructionLoss - Weight symmetry")
    print("=" * 60)
    
    dim_a, dim_b = 5, 8
    batch_size = 16
    
    # Create loss with equal weights
    criterion_equal = BijectiveReconstructionLoss(
        dim_a, dim_b,
        lambda_forward=0.5,
        lambda_backward=0.5,
        loss_type='mse'
    )
    
    # Create loss with asymmetric weights
    criterion_asym = BijectiveReconstructionLoss(
        dim_a, dim_b,
        lambda_forward=0.8,
        lambda_backward=0.2,
        loss_type='mse'
    )
    
    b_pred = torch.randn(batch_size, dim_b)
    b_target = b_pred.clone()  # Perfect forward prediction
    a_pred = torch.randn(batch_size, dim_a)
    a_target = a_pred.clone()  # Perfect backward prediction
    
    loss_equal = criterion_equal(b_pred, a_pred, b_target, a_target)
    
    # Create imperfect predictions
    a_pred_bad = a_pred + torch.randn_like(a_pred) * 0.5
    loss_asym = criterion_asym(b_pred, a_pred_bad, b_target, a_target)
    
    print(f"✓ Loss with equal weights: {loss_equal.item():.6f}")
    print(f"✓ Loss with asymmetric weights: {loss_asym.item():.6f}")
    print()


def test_loss_gradient_flow():
    """Test that gradients flow through loss."""
    print("Testing BijectiveReconstructionLoss - Gradient flow")
    print("=" * 60)
    
    dim_a, dim_b = 5, 8
    batch_size = 16
    
    criterion = BijectiveReconstructionLoss(dim_a, dim_b, loss_type='mse')
    
    b_pred = torch.randn(batch_size, dim_b, requires_grad=True)
    b_target = torch.randn(batch_size, dim_b)
    a_pred = torch.randn(batch_size, dim_a, requires_grad=True)
    a_target = torch.randn(batch_size, dim_a)
    
    loss = criterion(b_pred, a_pred, b_target, a_target)
    loss.backward()
    
    assert b_pred.grad is not None, "b_pred should have gradients"
    assert a_pred.grad is not None, "a_pred should have gradients"
    assert b_pred.grad.abs().sum() > 0, "b_pred gradients should be non-zero"
    assert a_pred.grad.abs().sum() > 0, "a_pred gradients should be non-zero"
    
    print("✓ Gradients flow correctly through loss")
    print()


def test_l1_loss():
    """Test L1 loss variant."""
    print("Testing BijectiveReconstructionLoss - L1 variant")
    print("=" * 60)
    
    dim_a, dim_b = 5, 8
    batch_size = 16
    
    criterion_mse = BijectiveReconstructionLoss(dim_a, dim_b, loss_type='mse')
    criterion_l1 = BijectiveReconstructionLoss(dim_a, dim_b, loss_type='l1')
    
    b_pred = torch.randn(batch_size, dim_b)
    b_target = torch.randn(batch_size, dim_b)
    a_pred = torch.randn(batch_size, dim_a)
    a_target = torch.randn(batch_size, dim_a)
    
    loss_mse = criterion_mse(b_pred, a_pred, b_target, a_target)
    loss_l1 = criterion_l1(b_pred, a_pred, b_target, a_target)
    
    print(f"✓ MSE loss: {loss_mse.item():.6f}")
    print(f"✓ L1 loss: {loss_l1.item():.6f}")
    print(f"✓ Losses are different: {not torch.isclose(loss_mse, loss_l1)}")
    print()


def test_simple_training():
    """Test simple training loop with minimal iterations."""
    print("Testing Simple Training Loop")
    print("=" * 60)
    
    dim_a, dim_b = 5, 8
    batch_size = 32
    n_iterations = 5
    
    # Create model
    model = RealNVP1D(dim_a=dim_a, dim_b=dim_b, n_blocks=4)
    criterion = BijectiveReconstructionLoss(dim_a, dim_b, loss_type='mse')
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Create dummy data
    a_data = torch.randn(100, dim_a)
    b_data = torch.randn(100, dim_b)
    dataset = torch.utils.data.TensorDataset(a_data, b_data)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Training
    initial_loss = None
    final_loss = None
    
    for iteration, (batch_a, batch_b) in enumerate(dataloader):
        if iteration >= n_iterations:
            break
        
        # Forward pass
        b_pred, a_pred, log_det = model(batch_a, batch_b)
        loss = criterion(b_pred, a_pred, batch_b, batch_a)
        
        if iteration == 0:
            initial_loss = loss.item()
        final_loss = loss.item()
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"Iteration {iteration+1}: Loss = {loss.item():.6f}")
    
    print(f"✓ Initial loss: {initial_loss:.6f}")
    print(f"✓ Final loss: {final_loss:.6f}")
    print(f"✓ Training loop completed successfully")
    print()


def test_loss_reduction():
    """Test that loss reduces with perfect predictions."""
    print("Testing Loss Reduction with Perfect Predictions")
    print("=" * 60)
    
    dim_a, dim_b = 5, 8
    batch_size = 16
    
    criterion = BijectiveReconstructionLoss(dim_a, dim_b, loss_type='mse')
    
    # Create targets
    b_target = torch.randn(batch_size, dim_b)
    a_target = torch.randn(batch_size, dim_a)
    
    # Perfect predictions
    b_pred_perfect = b_target.clone()
    a_pred_perfect = a_target.clone()
    
    # Imperfect predictions
    b_pred_bad = b_target + torch.randn_like(b_target) * 0.5
    a_pred_bad = a_target + torch.randn_like(a_target) * 0.5
    
    loss_perfect = criterion(b_pred_perfect, a_pred_perfect, b_target, a_target)
    loss_bad = criterion(b_pred_bad, a_pred_bad, b_target, a_target)
    
    print(f"Loss with perfect predictions: {loss_perfect.item():.6f}")
    print(f"Loss with imperfect predictions: {loss_bad.item():.6f}")
    print(f"Perfect loss < bad loss: {loss_perfect < loss_bad}")
    
    assert loss_perfect < loss_bad, "Perfect predictions should have lower loss"
    
    print("✓ Loss correctly favors better predictions")
    print()


if __name__ == "__main__":
    test_loss_computation()
    test_loss_symmetry()
    test_loss_gradient_flow()
    test_l1_loss()
    test_simple_training()
    test_loss_reduction()
    print("All loss and training tests passed!")
