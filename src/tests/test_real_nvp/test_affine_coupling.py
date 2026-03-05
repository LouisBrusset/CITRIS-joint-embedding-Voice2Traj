"""
Unit tests for AffineCoupling1D component.
Tests forward and inverse transformations, log-determinant computation.
"""

import torch
import torch.nn as nn
from joint_embedding_voice2traj.model.real_nvp import AffineCoupling1D


def test_affine_coupling_forward():
    """Test forward pass of AffineCoupling1D."""
    print("=" * 60)
    print("Testing AffineCoupling1D - Forward Transform")
    print("=" * 60)
    
    in_dim = 8
    batch_size = 16
    
    # Create mask (first half conditioned, second half transformed)
    mask = torch.cat([torch.ones(in_dim // 2), torch.zeros(in_dim // 2)])
    
    # Create coupling layer
    coupling = AffineCoupling1D(
        in_dim=in_dim,
        mask=mask,
        hidden_dims=[64, 64],
        use_tanh=True
    )
    
    # Create dummy input
    x = torch.randn(batch_size, in_dim)
    
    # Forward pass
    y, log_det = coupling(x, reverse=False)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Log-determinant shape: {log_det.shape}")
    
    # Verify shapes
    assert y.shape == x.shape, f"Output shape should match input shape"
    assert log_det.shape == (batch_size,), f"Log-det shape should be {(batch_size,)}"
    
    # Conditioned part should be unchanged
    x_cond = x[:, mask == 1]
    y_cond = y[:, mask == 1]
    assert torch.allclose(x_cond, y_cond), "Conditioned part should remain unchanged"
    
    print("✓ AffineCoupling1D forward pass OK")
    print(f"✓ Conditioned part unchanged: {torch.allclose(x_cond, y_cond)}")
    print(f"✓ Log-determinant range: [{log_det.min():.4f}, {log_det.max():.4f}]")
    print()


def test_affine_coupling_inverse():
    """Test inverse pass of AffineCoupling1D."""
    print("Testing AffineCoupling1D - Inverse Transform")
    print("=" * 60)
    
    in_dim = 8
    batch_size = 16
    
    mask = torch.cat([torch.ones(in_dim // 2), torch.zeros(in_dim // 2)])
    coupling = AffineCoupling1D(
        in_dim=in_dim,
        mask=mask,
        hidden_dims=[64, 64],
        use_tanh=True
    )
    
    # Original input
    x = torch.randn(batch_size, in_dim)
    
    # Forward then inverse
    with torch.no_grad():
        y, _ = coupling(x, reverse=False)
        x_reconstructed, _ = coupling(y, reverse=True)
    
    # Check reconstruction
    reconstruction_error = torch.norm(x - x_reconstructed)
    print(f"Reconstruction error (L2 norm): {reconstruction_error:.6f}")
    
    # Should be very close (numerical precision)
    assert reconstruction_error < 1e-5, f"Reconstruction error too large: {reconstruction_error}"
    
    print("✓ AffineCoupling1D inverse transformation OK")
    print(f"✓ Reconstruction accuracy: {torch.allclose(x, x_reconstructed, atol=1e-5)}")
    print()


def test_affine_coupling_log_det():
    """Test log-determinant computation."""
    print("Testing AffineCoupling1D - Log-Determinant")
    print("=" * 60)
    
    in_dim = 8
    batch_size = 16
    
    mask = torch.cat([torch.ones(in_dim // 2), torch.zeros(in_dim // 2)])
    coupling = AffineCoupling1D(
        in_dim=in_dim,
        mask=mask,
        hidden_dims=[64, 64],
        use_tanh=False  # Without tanh for easier numerical validation
    )
    
    x = torch.randn(batch_size, in_dim)
    
    # Forward with log_det
    y, log_det = coupling(x, reverse=False)
    
    print(f"Log-determinant values: min={log_det.min():.6f}, max={log_det.max():.6f}, mean={log_det.mean():.6f}")
    print(f"Log-determinant should be finite: {torch.isfinite(log_det).all()}")
    
    assert torch.isfinite(log_det).all(), "Log-determinant contains NaN or Inf"
    
    # Inverse should return None for log_det
    _, log_det_inv = coupling(y, reverse=True)
    assert log_det_inv is None, "Inverse should return None for log_det"
    
    print("✓ Log-determinant computation OK")
    print()


if __name__ == "__main__":
    test_affine_coupling_forward()
    test_affine_coupling_inverse()
    test_affine_coupling_log_det()
    print("All AffineCoupling1D tests passed!")
