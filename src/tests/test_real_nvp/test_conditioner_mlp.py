"""
Unit tests for ConditionerMLP component.
Tests the forward pass and parameter shapes.
"""

import torch
import torch.nn as nn
from joint_embedding_voice2traj.model.real_nvp import ConditionerMLP


def test_conditioner_mlp_forward():
    """Test forward pass of ConditionerMLP."""
    print("=" * 60)
    print("Testing ConditionerMLP")
    print("=" * 60)
    
    cond_dim = 4
    trans_dim = 4
    hidden_dims = [64, 64]
    batch_size = 16
    
    # Create conditioner
    conditioner = ConditionerMLP(
        cond_dim=cond_dim,
        trans_dim=trans_dim,
        hidden_dims=hidden_dims,
        use_tanh=True,
        scale_factor=1.0,
        shift_factor=0.0
    )
    
    # Create dummy input
    x_cond = torch.randn(batch_size, cond_dim)
    
    # Forward pass
    s, t = conditioner(x_cond)
    
    print(f"Input shape: {x_cond.shape}")
    print(f"Scale (s) output shape: {s.shape}")
    print(f"Shift (t) output shape: {t.shape}")
    
    # Verify shapes
    assert s.shape == (batch_size, trans_dim), f"Expected s shape {(batch_size, trans_dim)}, got {s.shape}"
    assert t.shape == (batch_size, trans_dim), f"Expected t shape {(batch_size, trans_dim)}, got {t.shape}"
    
    # Verify that s is clamped by tanh
    assert ((s >= -1.0) & (s <= 1.0)).all(), f"Scale should be clamped by tanh, got values in range [{s.min():.4f}, {s.max():.4f}]"
    
    print("✓ ConditionerMLP forward pass OK")
    print(f"✓ Scale range: [{s.min():.4f}, {s.max():.4f}]")
    print(f"✓ Shift range: [{t.min():.4f}, {t.max():.4f}]")
    print()


def test_conditioner_mlp_gradient():
    """Test that gradients flow through ConditionerMLP."""
    print("Testing ConditionerMLP gradients...")
    
    conditioner = ConditionerMLP(
        cond_dim=4,
        trans_dim=4,
        hidden_dims=[64, 64],
        use_tanh=True
    )
    
    x_cond = torch.randn(16, 4, requires_grad=True)
    s, t = conditioner(x_cond)
    
    # Backward pass
    loss = (s.sum() + t.sum())
    loss.backward()
    
    # Check that input has gradients
    assert x_cond.grad is not None, "Input should have gradients"
    assert x_cond.grad.abs().sum() > 0, "Input gradients should be non-zero"
    
    # Check that parameters have gradients
    for param in conditioner.parameters():
        if param.requires_grad:
            assert param.grad is not None, "Parameter should have gradients"
    
    print("✓ Gradients flow correctly through ConditionerMLP")
    print()


if __name__ == "__main__":
    test_conditioner_mlp_forward()
    test_conditioner_mlp_gradient()
    print("All ConditionerMLP tests passed!")
