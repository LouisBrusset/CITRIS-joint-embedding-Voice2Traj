<#
.SYNOPSIS
    Test management script for the project.

.DESCRIPTION
    Provides convenient commands for running tests and cleaning artifacts.

.EXAMPLE
    .\dev\test.ps1 run-all      # Run all tests
    .\dev\test.ps1 clean-all    # Clean pytest artifacts
    .\dev\test.ps1 help         # Show help
#>

param(
    [Parameter(Position = 0)]
    [string]$Command = "help"
)

function Show-Help {
    Write-Host "Test Management Script" -ForegroundColor Cyan
    Write-Host "=====================`n"
    Write-Host "Usage: .\dev\test.ps1 <command>`n"
    Write-Host "Commands:"
    Write-Host "  run-all           Run all pytest tests with verbose output"
    Write-Host "  run-real-nvp      Run RealNVP tests only"
    Write-Host "  run-x-lstm        Run xLSTM tests only"
    Write-Host "  run-lstm-normal   Run normal LSTM tests only"
    Write-Host "  run-ffnn-contrastive Run FFNN contrastive tests only"
    Write-Host "  run-wav2vect      Run wav2vect (ATC ASR) tests only"
    Write-Host "  clean-all         Clean pytest cache and artifacts"
    Write-Host "  help              Show this help message`n"
    Write-Host "Examples:"
    Write-Host "  .\dev\test.ps1 run-all"
    Write-Host "  .\dev\test.ps1 run-wav2vect"
    Write-Host "  .\dev\test.ps1 clean-all"
}

function Run-Tests-real-nvp {
    Write-Host "Running real-NVP tests..." -ForegroundColor Green
    uv run pytest -v src/tests/test_real_nvp/
}

function Run-Tests-x-lstm {
    Write-Host "Running xLSTM tests..." -ForegroundColor Green
    uv run pytest -v src/tests/test_x_lstm/
}

function Run-Tests-wav2vect {
    Write-Host "Running wav2vect (ATC ASR) tests..." -ForegroundColor Green
    uv run pytest -v -s src/tests/test_wav2vect/
}

function Run-Tests-lstm-normal {
    Write-Host "Running normal LSTM tests..." -ForegroundColor Green
    uv run pytest -v src/tests/test_lstm_normal/
}

function Run-Tests-ffnn-contrastive {
    Write-Host "Running FFNN contrastive tests..." -ForegroundColor Green
    uv run pytest -v src/tests/test_ffnn_contrastive/
}

function Clean-Tests-Artifacts {
    Write-Host "Cleaning pytest artifacts..." -ForegroundColor Green
    
    $patterns = @(
        "__pycache__",
        ".pytest_cache",
        "htmlcov",
        ".coverage"
    )
    
    foreach ($pattern in $patterns) {
        Get-ChildItem -Path . -Recurse -Name $pattern -Directory -ErrorAction SilentlyContinue | `
            ForEach-Object {
                $path = Join-Path (Get-Location) $_
                Write-Host "  Removing: $_"
                Remove-Item -Path $path -Recurse -Force -ErrorAction SilentlyContinue
            }
    }
    
    Get-ChildItem -Path . -Recurse -Name "*.pyc" -File -ErrorAction SilentlyContinue | `
        ForEach-Object {
            $path = Join-Path (Get-Location) $_
            Write-Host "  Removing: $_"
            Remove-Item -Path $path -Force -ErrorAction SilentlyContinue
        }
    
    Get-ChildItem -Path . -Recurse -Name ".coverage" -File -ErrorAction SilentlyContinue | `
        ForEach-Object {
            $path = Join-Path (Get-Location) $_
            Write-Host "  Removing: $_"
            Remove-Item -Path $path -Force -ErrorAction SilentlyContinue
        }
    
    # Generated text files from wav2vect tests
    Get-ChildItem -Path . -Recurse -Name "test_total_results.txt" -File -ErrorAction SilentlyContinue | `
        ForEach-Object {
            $path = Join-Path (Get-Location) $_
            Write-Host "  Removing: $_"
            Remove-Item -Path $path -Force -ErrorAction SilentlyContinue
        }
    
    Write-Host "Cleanup complete!" -ForegroundColor Green
}

# Execute command
switch ($Command.ToLower()) {
    "run-real-nvp"  { Run-Tests-real-nvp }
    "run-x-lstm"    { Run-Tests-x-lstm }
    "run-lstm-normal" { Run-Tests-lstm-normal }
    "run-ffnn-contrastive" { Run-Tests-ffnn-contrastive }
    "run-wav2vect"  { Run-Tests-wav2vect }
    "run-all"       { Run-Tests-real-nvp; Run-Tests-x-lstm; Run-Tests-wav2vect; Run-Tests-lstm-normal; Run-Tests-ffnn-contrastive }
    "clean-all"     { Clean-Tests-Artifacts }
    "help"          { Show-Help }
    default { 
        Write-Host "Unknown command: $Command" -ForegroundColor Red
        Write-Host ""
        Show-Help
        exit 1
    }
}
