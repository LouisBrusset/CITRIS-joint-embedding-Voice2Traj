# LSTM Normal Test Suite

This directory contains unit and integration tests for the components in
`joint_embedding_voice2traj.model.lstm_normal`.

## Files Overview

1. **test_lstm_predictor.py**
   - Tests `LSTMPredictor` creation and forward pass with `batch_first=True`
   - Tests `batch_first=False` output layout
   - Tests truncated BPTT path (`truncate_length`)
   - Tests invalid `parallel_combine` handling
   - Verifies gradient flow through all trainable parameters

2. **test_dataset_and_collate.py**
   - Tests `TimeSeriesDataset` tensor conversion and length
   - Tests optional sample transform application
   - Tests `pad_collate` with `batch_first=True`
   - Tests `pad_collate` with `batch_first=False`

3. **test_training.py**
   - Runs a short synthetic training loop
   - Verifies finite losses
   - Verifies one-step backward pass produces non-zero gradients

4. **test_total.py**
   - Lightweight end-to-end inference + loss integration test

## Run Tests

From the project root:

```bash
uv run pytest -v src/tests/test_lstm_normal/
```

Run a single file:

```bash
uv run pytest -v src/tests/test_lstm_normal/test_lstm_predictor.py
```
