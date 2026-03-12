# CITRIS-joint-embedding-Voice2Traj

This repository contains a Python package for training and evaluating several building blocks involved in mapping ATC voice communications to aircraft trajectory representations.

The codebase currently groups four main modeling families:

- ATC speech representation and transcription with a fine-tuned Wav2Vec2 model.
- Trajectory forecasting with a standard LSTM predictor.
- Sequence modeling with xLSTM blocks.
- Cross-modal alignment with feed-forward contrastive encoders and a RealNVP bijection layer.

The project is part of the CITRIS aviation research context and is designed as a reusable Python package rather than a CLI-first application.

## Table of Contents

1. [Table of Contents](#table-of-contents)
2. [Project Scope](#project-scope)
3. [Installation](#installation)
4. [User Guide](#user-guide)
5. [How does it work?](#how-does-it-work)
6. [Testing](#testing)
7. [File Structure](#file-structure)
8. [Sources and References](#sources-and-references)

## Project Scope

The package exposes a root-level public API so external code can import the main classes directly:

```python
from joint_embedding_voice2traj import (
    ATCDecoder,
    ATCEncoder,
    ATCTranscriptor,
    FFNN,
    InfoNCELoss,
    LSTMPredictor,
    RealNVP1D,
    TrajectoryMSELoss,
    xLSTM,
    ...
)
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/LouisBrusset/CITRIS-joint-embedding-Voice2Traj.git
cd CITRIS-joint-embedding-Voice2Traj
```

2. Create and activate a virtual environment.

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

With uv:

```powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1
```

3. Install the package in editable mode:

```bash
uv pip install -e .
```

Notes:

- The package metadata is defined in `pyproject.toml`.
- The current project configuration targets Python 3.12.
- On Windows, the default deep learning backend declared in the project is `torch-directml`.

## User Guide

### Import the package from external code

Once installed, the main classes can be imported from the package root:

```python
from joint_embedding_voice2traj import xLSTM, RealNVP1D, ATCTranscriptor
```

You can still import from submodules if you want a narrower dependency surface:

```python
from joint_embedding_voice2traj.model.x_lstm import xLSTM
from joint_embedding_voice2traj.model.real_nvp import RealNVP1D
```

### Quick example: trajectory model

```python
import torch

from joint_embedding_voice2traj import TrajectoryMSELoss, xLSTM

model = xLSTM(
    input_size=6,
    hidden_size=32,
    num_blocks=4,
    block_types=["s", "m", "s", "m"],
    num_heads=4,
    head_dim=8,
    prediction_steps=1,
)

x = torch.randn(8, 11, 6)
target = torch.randn(8, 1, 6)

prediction = model(x)
loss = TrajectoryMSELoss()(prediction, target)
```

### Quick example: ATC audio transcription

```python
from joint_embedding_voice2traj import ATCTranscriptor

transcriptor = ATCTranscriptor(use_lm=False, output_hidden_states=False)
result = transcriptor.forward(audio_path="path/to/atc_audio.mp3", return_representation=True)

print(result["text"])
print(result["representation"].shape)
```

### Model assets

The repository already contains a local copy of the ATC Wav2Vec2 model assets under `models/`.
If a Hugging Face token is needed for a remote fetch, the code also looks for:

- `HF_TOKEN` in the environment.
- `huggingface_token.json` in the repository root.
- `huggingface_token.json` next to the wav2vect module.

## How does it work?

The package is organized around independent but compatible modeling blocks.

### 1. ATC speech encoding and decoding

`joint_embedding_voice2traj.model.wav2vect` provides:

- `ATCEncoder` to transform audio into hidden representations.
- `ATCDecoder` to decode hidden states into text.
- `ATCTranscriptor` to run the full audio-to-text pipeline.

The implementation is centered on the ATC fine-tuned Wav2Vec2-XLS-R model and supports local model persistence under `models/`.

### 2. Standard LSTM trajectory predictor

`joint_embedding_voice2traj.model.lstm_normal` provides:

- `LSTMPredictor` for multivariate time-series forecasting.
- `TimeSeriesDataset` for paired input-target samples.
- `pad_collate` for variable-length batching.

This module is the simplest baseline for future trajectory prediction experiments.

### 3. xLSTM sequence modeling

`joint_embedding_voice2traj.model.x_lstm` implements:

- `sLSTMCell` and `mLSTMCell`.
- `xLSTMBlock` for residual pre-norm blocks.
- `xLSTM` for end-to-end sequence prediction.
- `TrajectoryMSELoss` for training supervision.

This part of the repository follows the ideas from the xLSTM paper while keeping the implementation compact and testable.

### 4. Contrastive joint embedding and bijection

Two modules cover the voice/trajectory alignment space:

- `joint_embedding_voice2traj.model.ffnn_contrastive` for dual encoders and symmetric InfoNCE training.
- `joint_embedding_voice2traj.model.real_nvp` for an invertible mapping between representation spaces.

Together they support experiments where voice and trajectory embeddings are pushed into a shared space and related through a reversible transformation.

## Testing

Tests are organized under `src/tests/` and can be launched per subsystem.

On Windows PowerShell:

```powershell
.\dev\test.ps1 run-all
.\dev\test.ps1 run-real-nvp
.\dev\test.ps1 run-x-lstm
.\dev\test.ps1 run-lstm-normal
.\dev\test.ps1 run-ffnn-contrastive
.\dev\test.ps1 run-wav2vect

.\dev\test.ps1 clean-all
```

On Unix-like systems:

```bash
make test-run-all
make test-run-real-nvp
make test-run-x-lstm
make test-run-lstm-normal
make test-run-ffnn-contrastive
make test-run-wav2vect

make test-clean-all
```

Notes:

- The wav2vect tests rely on a real MP3 sample and a pretrained speech model, so they are heavier than the other suites.
You will in fact need to have ffmpeg installed and available in your PATH for the audio processing to work (if you are using the .mp3 format).
- Coverage artifacts are written to `htmlcov/`.

## File Structure

```text
CITRIS-joint-embedding-Voice2Traj/
|-- LICENSE
|-- Makefile
|-- README.md
|-- pyproject.toml
|-- uv.lock
|-- .gitignore
|-- .python-version
|-- .venv/
|
|-- data/
|-- dev/
|   `-- test.ps1
|-- models/
|   `-- wav2vec2-xls-r-300m-en-atc-uwb-atcc-and-atcosim/
|-- results/
|-- scripts/
|
`-- src/
    |-- joint_embedding_voice2traj/
    |   |-- __init__.py
    |   |-- ml_tools/
    |   |   |-- device_selection.py
    |   |   |-- random_seeds_setting.py
    |   |   `-- train_callbacks.py
    |   `-- model/
    |       |-- ffnn_contrastive.py
    |       |-- huggingface_token.json
    |       |-- lstm_normal.py
    |       |-- real_nvp.py
    |       |-- wav2vect.py
    |       `-- x_lstm.py
    `-- tests/
        |-- TESTING.md
        |-- test_ffnn_contrastive/
        |   |-- README.md
        |   |-- test_ffnn.py
        |   |-- test_info_nce_loss.py
        |   |-- test_pair_dataset.py
        |   |-- test_total.py
        |   `-- test_training.py
        |-- test_lstm_normal/
        |   |-- README.md
        |   |-- test_dataset_and_collate.py
        |   |-- test_lstm_predictor.py
        |   |-- test_total.py
        |   `-- test_training.py
        |-- test_real_nvp/
        |   |-- README.md
        |   |-- test_actnorm.py
        |   |-- test_affine_coupling.py
        |   |-- test_bijectivity.py
        |   |-- test_conditioner_mlp.py
        |   |-- test_loss_and_training.py
        |   |-- test_real_nvp_basic.py
        |   `-- test_total.py
        |-- test_wav2vect/
        |   |-- README.md
        |   |-- test_atc_decoder.py
        |   |-- test_atc_encoder.py
        |   |-- test_atc_transcriptor.py
        |   |-- test_total.py
        |   |-- test_total_results.txt
        |   `-- test_voice_features-koak_app_20260205_025019.mp3
        `-- test_x_lstm/
            |-- README.md
            |-- test_block_diagonal.py
            |-- test_mlstm_cell.py
            |-- test_slstm_cell.py
            |-- test_total.py
            |-- test_training.py
            |-- test_trajectory_mse_loss.py
            |-- test_xlstm_block.py
            `-- test_xlstm_model.py
```

## Sources and References

The repository draws on the following main references.

### Research context

- CITRIS Aviation: https://citris-uc.org/

### xLSTM

- Beck, M. et al. (2024), xLSTM: Extended Long Short-Term Memory.
  arXiv: https://arxiv.org/abs/2405.04517

### RealNVP and normalizing flows

- Dinh, L., Sohl-Dickstein, J., Bengio, S. (2017), Density Estimation using Real NVP.
  arXiv: https://arxiv.org/abs/1605.08803

### Contrastive learning objective

- van den Oord, A., Li, Y., Vinyals, O. (2018), Representation Learning with Contrastive Predictive Coding.
  arXiv: https://arxiv.org/abs/1807.03748

### ATC speech model and speech representation

- Zuluaga-Gomez, J. et al. (2022), How to Improve Automatic Speech Recognition for Air Traffic Control.
  arXiv: https://arxiv.org/abs/2203.16822
- Hugging Face model used in this repository:
  https://huggingface.co/Jzuluaga/wav2vec2-xls-r-300m-en-atc-uwb-atcc-and-atcosim
- Wav2Vec2 / XLS-R background:
  https://huggingface.co/facebook/wav2vec2-xls-r-300m

### Tooling and libraries

- PyTorch: https://pytorch.org/
- Transformers: https://huggingface.co/docs/transformers/index
- Torchaudio: https://pytorch.org/audio/stable/index.html
