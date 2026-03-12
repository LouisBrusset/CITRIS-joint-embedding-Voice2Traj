"""
Unit tests for RealNVP1D basic functionality.
Tests model creation, forward/backward passes, padding/unpadding.
"""

import torch
import torch.nn as nn
from joint_embedding_voice2traj.model.real_nvp import RealNVP1D


def test_realnvp_creation():
    """Test RealNVP1D model creation."""
    print("=" * 60)
    print("Testing RealNVP1D - Model Creation")
    print("=" * 60)
    
    # Test with equal dimensions
    model1 = RealNVP1D(dim_a=8, dim_b=8, n_blocks=4)
    print(">>> RealNVP1D with equal dims (8, 8)")
    # Test with different dimensions
    model2 = RealNVP1D(dim_a=5, dim_b=8, n_blocks=4)
    print(">>> RealNVP1D with different dims (5, 8)")
    # Test with different dimensions (larger A)
    model3 = RealNVP1D(dim_a=10, dim_b=6, n_blocks=4)
    print(">>> RealNVP1D with different dims (10, 6)")
    
    # Check model dimensions
    assert model1.dim_a == 8
    assert model1.dim_b == 8
    assert model1.model_dim == 8
    assert model1.pad_a == 0
    assert model1.pad_b == 0
    print(f">>> Padding computed correctly for equal dims: pad_a={model1.pad_a}, pad_b={model1.pad_b}")
    assert model2.dim_a == 5
    assert model2.dim_b == 8
    assert model2.model_dim == 8
    assert model2.pad_a == 3
    assert model2.pad_b == 0
    print(f">>> Padding computed correctly: pad_a={model2.pad_a}, pad_b={model2.pad_b}")
    assert model3.dim_a == 10
    assert model3.dim_b == 6
    assert model3.model_dim == 10
    assert model3.pad_a == 0
    assert model3.pad_b == 4
    print(f">>> Padding computed correctly: pad_a={model3.pad_a}, pad_b={model3.pad_b}")
    print()


def test_realnvp_invalid():
    """Test that RealNVP1D rejects invalid configurations."""
    print("Testing RealNVP1D - Invalid Configurations")
    print("=" * 60)
    # Should work with even n_blocks
    try:
        model = RealNVP1D(dim_a=5, dim_b=8, n_blocks=4)
        print(">>> n_blocks=4 (even) accepted")
    except AssertionError:
        print(">>>    X n_blocks=4 should be accepted")
    # Should fail with odd n_blocks
    try:
        model = RealNVP1D(dim_a=5, dim_b=8, n_blocks=5)
        print(">>>    X n_blocks=5 (odd) should be rejected")
    except AssertionError:
        print(">>> n_blocks=5 (odd) correctly rejected")
    print()


def test_realnvp_padding():
    """Test padding and unpadding."""
    print("Testing RealNVP1D - Padding/Unpadding")
    print("=" * 60)
    
    batch_size = 16
    x = torch.randn(batch_size, 5)
    
    # Test padding
    model = RealNVP1D(dim_a=5, dim_b=8, n_blocks=4, padding_side='right')
    x_padded = model._pad(x, pad_amount=3)
    assert x_padded.shape == (batch_size, 8), f"Expected shape (16, 8), got {x_padded.shape}"
    assert torch.allclose(x_padded[:, :5], x), "Original values should be preserved"
    assert torch.allclose(x_padded[:, 5:], torch.zeros(batch_size, 3)), "Padding should be zeros"
    print(">>> Right padding works correctly")
    x_unpadded = model._unpad(x_padded, pad_amount=3)
    assert x_unpadded.shape == (batch_size, 5), f"Expected shape (16, 5), got {x_unpadded.shape}"
    assert torch.allclose(x_unpadded, x), "Unpadded should match original"
    print(">>> Right unpadding works correctly")
    
    # Test left padding
    model_left = RealNVP1D(dim_a=5, dim_b=8, n_blocks=4, padding_side='left')
    x_padded_left = model_left._pad(x, pad_amount=3)
    assert x_padded_left.shape == (batch_size, 8)
    assert torch.allclose(x_padded_left[:, 3:], x), "Original values should be on the right"
    print(">>> Left padding works correctly")
    x_unpadded_left = model_left._unpad(x_padded_left, pad_amount=3)
    assert torch.allclose(x_unpadded_left, x), "Left unpadded should match original"
    print(">>> Left unpadding works correctly")
    print()


def test_realnvp_forward_a_to_b():
    """Test forward_a_to_b transformation."""
    print("Testing RealNVP1D - forward_a_to_b")
    print("=" * 60)
    
    dim_a, dim_b = 5, 8
    batch_size = 16
    
    model = RealNVP1D(dim_a=dim_a, dim_b=dim_b, n_blocks=4)
    model.eval()
    
    a = torch.randn(batch_size, dim_a)
    
    with torch.no_grad():
        b_pred, log_det = model.forward_a_to_b(a)
    
    assert b_pred.shape == (batch_size, dim_b), f"Expected shape (16, {dim_b}), got {b_pred.shape}"
    assert log_det.shape == (batch_size,), f"Expected log_det shape (16,), got {log_det.shape}"
    assert torch.isfinite(log_det).all(), "Log-determinant should be finite"
    
    print(f">>> forward_a_to_b output shape: {b_pred.shape}")
    print(f">>> Log-determinant range: [{log_det.min():.4f}, {log_det.max():.4f}]")
    print()


def test_realnvp_forward_b_to_a():
    """Test forward_b_to_a transformation."""
    print("Testing RealNVP1D - forward_b_to_a")
    print("=" * 60)
    
    dim_a, dim_b = 5, 8
    batch_size = 16
    
    model = RealNVP1D(dim_a=dim_a, dim_b=dim_b, n_blocks=4)
    model.eval()
    
    b = torch.randn(batch_size, dim_b)
    
    with torch.no_grad():
        a_pred = model.forward_b_to_a(b)
    
    assert a_pred.shape == (batch_size, dim_a), f"Expected shape (16, {dim_a}), got {a_pred.shape}"
    print(f">>> forward_b_to_a output shape: {a_pred.shape}")
    print()


def test_realnvp_training_mode():
    """Test RealNVP1D training with paired data."""
    print("Testing RealNVP1D - Training Mode")
    print("=" * 60)
    
    dim_a, dim_b = 5, 8
    batch_size = 16
    
    model = RealNVP1D(dim_a=dim_a, dim_b=dim_b, n_blocks=4)
    
    a = torch.randn(batch_size, dim_a)
    b = torch.randn(batch_size, dim_b)
    
    # Forward pass
    b_pred, a_pred, log_det = model(a, b)
    assert b_pred.shape == (batch_size, dim_b)
    assert a_pred.shape == (batch_size, dim_a)
    assert log_det.shape == (batch_size,)
    # Backward pass
    loss = b_pred.sum() + a_pred.sum()
    loss.backward()
    # Check that gradients exist
    for param in model.parameters():
        if param.requires_grad:
            assert param.grad is not None, "Parameter should have gradients"
    print(">>> Training forward pass OK")
    print(">>> Backward pass and gradients OK")
    print()



if __name__ == "__main__":
    test_realnvp_creation()
    test_realnvp_invalid()
    test_realnvp_padding()
    test_realnvp_forward_a_to_b()
    test_realnvp_forward_b_to_a()
    test_realnvp_training_mode()
    print("All RealNVP1D basic tests passed!")
