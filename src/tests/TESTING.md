# Testing Guide

This document explains how to run tests in this project.

## Quick Start

### On Windows (PowerShell)

The project includes a PowerShell script for test management:

```powershell
# Run all tests
.\dev\test.ps1 run-all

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

Tests are organized in `src/tests
/`:

- `test_real_nvp/`: Tests for RealNVP model components and training
- 