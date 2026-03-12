# Makefile for Windows with make not available
# For Windows users: Use PowerShell scripts instead (dev/test.ps1)
# For Unix/Linux/Mac users: Use these targets

.PHONY: test-run-all test-clean-all help

help:
	@echo "Available targets:"
	@echo "  test-run-all       Run all pytest tests with uv"
	@echo "  test-run-real-nvp  Run tests for Real NVP"
	@echo "  test-run-x-lstm    Run tests for xLSTM"
	@echo "  test-run-wav2vect  Run tests for wav2vect"
	@echo "  test-run-lstm-normal Run normal LSTM tests"
	@echo "  test-run-ffnn-contrastive Run FFNN contrastive tests"
	@echo "  test-clean-all     Clean pytest cache and artifacts"

test-run-real-nvp:
	@echo "Running all tests..."
	uv run pytest -v src/tests/test_real_nvp/

test-run-x-lstm:
	@echo "Running xLSTM tests..."
	uv run pytest -v src/tests/test_x_lstm/

test-run-wav2vect:
	@echo "Running wav2vect tests..."
	uv run pytest -v src/tests/test_wav2vect/

test-run-lstm-normal:
	@echo "Running normal LSTM tests..."
	uv run pytest -v src/tests/test_lstm_normal/

test-run-ffnn-contrastive:
	@echo "Running FFNN contrastive tests..."
	uv run pytest -v src/tests/test_ffnn_contrastive/

test-run-all: test-run-real-nvp test-run-x-lstm test-run-wav2vect test-run-lstm-normal test-run-ffnn-contrastive

test-clean-all:
	@echo "Cleaning pytest artifacts..."
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name .coverage -delete 2>/dev/null || true
	find . -type f -name "test_total_results.txt" -delete 2>/dev/null || true
	@echo "Cleanup complete"


