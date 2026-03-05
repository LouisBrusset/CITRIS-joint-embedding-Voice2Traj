"""
Unit tests for ActNorm1D component.
Tests initialization, forward and inverse transformations.
"""

import torch
import torch.nn as nn
from joint_embedding_voice2traj.model.real_nvp import ActNorm1D


def test_actnorm_initialization():
    """Test that ActNorm initializes properly on first batch."""
    print("=" * 60)
    print("Testing ActNorm1D - Initialization")
    print("=" * 60)
    
    in_dim = 8
    batch_size = 16
    
    actnorm = ActNorm1D(in_dim=in_dim)
    
    # Initially not initialized
    assert not actnorm.initialized, "ActNorm should start uninitialized"
    print("✓ ActNorm starts uninitialized")
    
    # Create first batch
    x = torch.randn(batch_size, in_dim)
    
    # Forward pass initializes
    y, log_det = actnorm(x, reverse=False)
    
    assert actnorm.initialized, "ActNorm should be initialized after first forward pass"
    print("✓ ActNorm initialized after first batch")
    
    # Check that output has zero mean and unit variance (approximately)
    y_mean = y.mean(dim=0)
    y_std = y.std(dim=0)
    
    print(f"Output mean: {y_mean.abs().max():.6f} (should be ~0)")
    print(f"Output std: {y_std.abs().mean():.6f} (should be ~1)")
    
    assert y_mean.abs().max() < 0.1, "Output should have near-zero mean"
    assert (y_std - 1.0).abs().mean() < 0.2, "Output should have near-unit variance"
    
    print("✓ Output has zero mean and unit variance")
    print()


def test_actnorm_forward_inverse():
    """Test forward and inverse passes."""
    print("Testing ActNorm1D - Forward/Inverse")
    print("=" * 60)
    
    in_dim = 8
    batch_size = 16
    
    actnorm = ActNorm1D(in_dim=in_dim)
    x = torch.randn(batch_size, in_dim)
    
    with torch.no_grad():
        # Forward
        y, log_det = actnorm(x, reverse=False)
        
        # Inverse
        x_reconstructed, log_det_inv = actnorm(y, reverse=True)
    
    # Check reconstruction
    reconstruction_error = torch.norm(x - x_reconstructed)
    print(f"Reconstruction error (L2 norm): {reconstruction_error:.6f}")
    
    assert reconstruction_error < 1e-5, f"Reconstruction error too large: {reconstruction_error}"
    assert log_det_inv is None, "Inverse should return None for log_det"
    
    print("✓ Forward/inverse reconstruction OK")
    print(f"✓ Log-determinant is finite: {torch.isfinite(log_det).all()}")
    print()


def test_actnorm_log_det():
    """Test log-determinant computation."""
    print("Testing ActNorm1D - Log-Determinant")
    print("=" * 60)
    
    in_dim = 8
    batch_size = 16
    
    actnorm = ActNorm1D(in_dim=in_dim)
    x = torch.randn(batch_size, in_dim)
    
    y, log_det = actnorm(x, reverse=False)
    
    # Log-det should be sum of log_scale
    expected_log_det = actnorm.log_scale.sum().expand(batch_size)
    
    print(f"Log-determinant shape: {log_det.shape}")
    print(f"Log-determinant value (should be constant): {log_det[0]:.6f}")
    print(f"All values equal: {torch.allclose(log_det, log_det[0])}")
    
    assert torch.allclose(log_det, log_det[0]), "Log-det should be constant across batch"
    assert torch.isfinite(log_det).all(), "Log-determinant should be finite"
    
    print("✓ Log-determinant computation OK")
    print()


def test_actnorm_inverse_method():
    """Test the inverse() method."""
    print("Testing ActNorm1D - inverse() method")
    print("=" * 60)
    
    in_dim = 8
    batch_size = 16
    
    actnorm = ActNorm1D(in_dim=in_dim)
    x = torch.randn(batch_size, in_dim)
    
    with torch.no_grad():
        y, _ = actnorm(x, reverse=False)
        x_reconstructed = actnorm.inverse(y)
    
    reconstruction_error = torch.norm(x - x_reconstructed)
    assert reconstruction_error < 1e-5, f"Reconstruction error too large: {reconstruction_error}"
    
    print("✓ inverse() method works correctly")
    print()


if __name__ == "__main__":
    test_actnorm_initialization()
    test_actnorm_forward_inverse()
    test_actnorm_log_det()
    test_actnorm_inverse_method()
    print("All ActNorm1D tests passed!")
