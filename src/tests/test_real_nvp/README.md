# RealNVP1D Test Suite

This directory contains comprehensive unit tests for the RealNVP1D model and its components.

## Files Overview

1. **test_total.py** (Complete training example)
   - Full training loop with dummy data
   - Tests model training, inference, and bijectivity
   - Usage: `pytest test_total.py`

2. **test_conditioner_mlp.py** (ConditionerMLP component)
   - Tests forward pass
   - Verifies output shapes and constraints (tanh clamping)
   - Tests gradient flow
   - Usage: `pytest test_conditioner_mlp.py`

3. **test_affine_coupling.py** (AffineCoupling1D component)
   - Tests forward transformation
   - Tests inverse transformation and reconstruction
   - Tests log-determinant computation
   - Verifies mask-based splitting
   - Usage: `pytest test_affine_coupling.py`

4. **test_actnorm.py** (ActNorm1D component)
   - Tests initialization on first batch
   - Tests forward/inverse transformations
   - Tests log-determinant computation
   - Verifies output normalization
   - Usage: `pytest test_actnorm.py`

5. **test_real_nvp_basic.py** (RealNVP1D basic functionality)
   - Tests model creation with different configurations
   - Tests padding/unpadding with different strategies
   - Tests forward_a_to_b and forward_b_to_a
   - Tests training mode with gradient flow
   - Usage: `pytest test_real_nvp_basic.py`

6. **test_bijectivity.py** (Bijectivity and cycle consistency)
   - Tests A -> B -> A cycle consistency
   - Tests B -> A -> B cycle consistency
   - Tests with different padding strategies (left/right)
   - Tests with different dimension configurations
   - Provides reconstruction error statistics
   - Usage: `pytest test_bijectivity.py`

7. **test_loss_and_training.py** (Loss function and training)
   - Tests BijectiveReconstructionLoss computation
   - Tests loss weighting (lambda parameters)
   - Tests gradient flow through loss
   - Tests both MSE and L1 loss variants
   - Tests simple training loop
   - Usage: `pytest test_loss_and_training.py`

## Running Tests with Pytest

### Run all tests:
```bash
cd src/tests/test_real_nvp
uv run pytest
# or from project root
uv run pytest src/tests/test_real_nvp/
```

### Run specific test file:
```bash
uv run pytest test_affine_coupling.py
uv run pytest test_bijectivity.py::test_bijectivity_a_to_b_to_a
# etc.
```

### Run with verbose output:
```bash
uv run pytest -v
uv run pytest -v src/tests/test_real_nvp/
```

### Run with coverage:
```bash
uv run pytest --cov=src.joint_embedding_voice2traj.model.real_nvp
```

### Using Makefile (from project root):
```bash
make test-run-all   # Run all tests
make test-clean-all # Clean pytest cache and artifacts
```

## Test Coverage

The test suite covers:

✓ **Individual component functionality:**
  - ConditionerMLP: output shapes, tanh clamping, gradients
  - AffineCoupling1D: forward/inverse, log-det, masking
  - ActNorm1D: initialization, normalization, invertibility
  
✓ **Model-level functionality:**
  - Creation with various dimension configurations
  - Even/odd block validation
  - Padding and unpadding operations
  - Forward transforms (A->B and B->A)
  
✓ **Bijectivity properties:**
  - Cycle consistency A -> B -> A
  - Cycle consistency B -> A -> B
  - Different padding strategies
  - Various dimension configurations
  - Reconstruction error statistics
  
✓ **Loss and training:**
  - Loss computation and gradient flow
  - Loss weighting (lambda parameters)
  - Different loss types (MSE, L1)
  - Simple training loop execution

## Expected Test Results

All tests should pass with:
- Reconstruction errors < 0.1 (relative L2 norm)
- Log-determinants finite and well-behaved
- Gradients flowing correctly through all modules
- Training loss decreasing over iterations

## Notes

- Tests use relatively small models for speed (hidden_dims=[64, 64] to [128, 128])
- Batch sizes are typically 16 for efficiency
- Reconstruction tolerances are set to 1e-4 for numerical stability
- Tests organized by pytest naming conventions (test_*.py files, test_* functions)
- Tests use assertions for validation
- Can extend with fixtures and parametrization if needed
