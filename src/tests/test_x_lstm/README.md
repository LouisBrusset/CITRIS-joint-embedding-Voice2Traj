# xLSTM Test Suite

This directory contains unit and integration tests for the xLSTM architecture in `joint_embedding_voice2traj.model.x_lstm`.

## Files Overview

1. **test_block_diagonal.py**
   - Tests block construction constraints
   - Verifies output shape and finite outputs
   - Checks gradient flow

2. **test_slstm_cell.py**
   - Tests `sLSTMCell` forward pass
   - Verifies state/output tensor shapes
   - Checks invalid head configuration
   - Checks gradient flow

3. **test_mlstm_cell.py**
   - Tests `mLSTMCell` forward pass
   - Verifies matrix-memory and normalizer shapes
   - Checks gradient flow

4. **test_xlstm_block.py**
   - Tests `xLSTMBlock` with both `'s'` and `'m'` cell types
   - Verifies residual output and returned states
   - Checks invalid cell type handling

5. **test_xlstm_model.py**
   - Tests full `xLSTM` model creation and forward pass
   - Verifies output shape `(batch, prediction_steps, input_size)`
   - Checks invalid `block_types` length
   - Checks gradient flow through complete model

6. **test_trajectory_mse_loss.py**
   - Tests `TrajectoryMSELoss` in per-sample and batch-average modes
   - Validates perfect-vs-noisy ordering

7. **test_training.py**
   - Runs a short training loop with synthetic trajectories
   - Recreates trajectory generation logic from `x_lstm.py` example
   - Verifies finite losses and non-zero gradients

8. **test_total.py**
   - Lightweight end-to-end inference + loss integration test

## Run Tests

From the project root:

```bash
pytest src/tests/test_x_lstm -v
```

Run a single file:

```bash
pytest src/tests/test_x_lstm/test_training.py -v
```
