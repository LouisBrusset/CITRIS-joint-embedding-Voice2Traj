# Testing Guide

This document explains how to run tests in this project.

## Quick Start

### On Windows (PowerShell)

The project includes a PowerShell script for test management:

```powershell
# Run all tests
.\dev\test.ps1 run-all

# Run a specific test suite
.\dev\test.ps1 run-real-nvp
.\dev\test.ps1 run-x-lstm
.\dev\test.ps1 run-lstm-normal
.\dev\test.ps1 run-ffnn-contrastive
.\dev\test.ps1 run-wav2vect

# Clean pytest artifacts
.\dev\test.ps1 clean-all

# Show help
.\dev\test.ps1 help
```

### On Unix/Linux/Mac

Use the Makefile:

```bash
# Run all tests
make test-run-all

# Clean pytest artifacts
make test-clean-all

# Show help
make help
```

### Direct pytest usage (Any platform)

You can also run pytest directly with uv:

```bash
# Run all tests
uv run pytest -v src/tests/test_real_nvp/
uv run pytest -v src/tests/test_x_lstm/
uv run pytest -v src/tests/test_lstm_normal/
uv run pytest -v src/tests/test_ffnn_contrastive/
uv run pytest -v -s src/tests/test_wav2vect/

# Run specific test file
uv run pytest -v src/tests/test_real_nvp/test_bijectivity.py

# Run specific test function
uv run pytest -v src/tests/test_real_nvp/test_bijectivity.py::test_bijectivity_a_to_b_to_a

# Run with coverage report
uv run pytest --cov=src.joint_embedding_voice2traj.model.real_nvp src/tests/test_real_nvp/

# Run in watch mode (requires pytest-watch)
uv run pytest-watch src/tests/test_real_nvp/
```

## Test Structure

Tests are organized in `src/tests/`:

- `test_real_nvp/`: Tests for RealNVP model components and training
- `test_x_lstm/`: Tests for the xLSTM architecture components and training
- `test_lstm_normal/`: Tests for the normal LSTM predictor, dataset, collate, and training
- `test_ffnn_contrastive/`: Tests for FFNN encoders, InfoNCE loss, pair dataset, and contrastive training
- `test_wav2vect/`: Tests for the ATC speech encoder/decoder (Wav2Vec2-based)

### Notes on wav2vect tests

The wav2vect tests load a large pretrained model (~1.2 GB) from Hugging Face on first run.
Subsequent runs use the cached model. Use `-s` to see print output:

```bash
uv run pytest -v -s src/tests/test_wav2vect/
```

The full pipeline test (`test_total.py`) writes its results to
`src/tests/test_wav2vect/test_total_results.txt`.