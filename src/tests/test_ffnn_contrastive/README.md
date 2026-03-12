# FFNN Contrastive Test Suite

This directory contains unit and integration tests for the components in
`joint_embedding_voice2traj.model.ffnn_contrastive`.

## Files Overview

1. **test_ffnn.py**
   - Tests `FFNN` creation and forward output shape
   - Tests optional batch normalization path
   - Verifies gradient flow through trainable parameters

2. **test_info_nce_loss.py**
   - Tests `InfoNCELoss` output is a finite scalar
   - Verifies aligned pairs produce lower loss than shuffled pairs
   - Verifies gradient flow to both input embedding tensors

3. **test_pair_dataset.py**
   - Tests `PairDataset` conversion from NumPy arrays
   - Tests `PairDataset` support for torch tensors
   - Tests assertion on mismatched dataset lengths

4. **test_training.py**
   - Runs a short contrastive training loop on synthetic correlated features
   - Verifies finite losses and non-zero gradients

5. **test_total.py**
   - Lightweight end-to-end dual-encoder + InfoNCE integration test

## Run Tests

From the project root:

```bash
uv run pytest -v src/tests/test_ffnn_contrastive/
```

Run a single file:

```bash
uv run pytest -v src/tests/test_ffnn_contrastive/test_training.py
```
