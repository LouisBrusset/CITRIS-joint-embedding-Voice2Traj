# Makefile for Windows with make not available
# For Windows users: Use PowerShell scripts instead (dev/test.ps1)
# For Unix/Linux/Mac users: Use these targets

.PHONY: test-run-all test-clean-all help

help:
	@echo "Available targets:"
	@echo "  test-run-all       Run all pytest tests with uv"
	@echo "  test-clean-all     Clean pytest cache and artifacts"

test-run-real-nvp:
	@echo "Running all tests..."
	uv run pytest -v src/tests/test_real_nvp/

test-run-x-lstm:
	@echo "Running xLSTM tests..."
	uv run pytest -v src/tests/test_x_lstm/

test-run-all: test-run-real-nvp test-run-x-lstm

test-clean-all:
	@echo "Cleaning pytest artifacts..."
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name .coverage -delete 2>/dev/null || true
	@echo "Cleanup complete"


