"""config_ablation.py — Shared configuration for the ablation study."""
from __future__ import annotations
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[4]  # repo root

# Towers present in the dataset
TOWERS: list[str] = [
    "knuq_gnd_twr",
    "koak_del_gnd_twr",
    "koak_norcal_app",
    "ksfo_del_gnd_alt__twr_alt__2",
    "ksfo_koak_norcal_dep",
    "ksfo_norcal_app2_l",
    "ksjc_del_gnd",
    "ksjc_twr2",
]

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------
VOICE_EMBEDDING_DIR: Path = Path("D:/joint_dataset_voice_embedding")
TRAJ_EMBEDDING_DIR:  Path = Path("D:/joint_dataset_traj_embedding")
VOICE_MODEL: str = "whisper"

# ---------------------------------------------------------------------------
# Embedding dimensions
# ---------------------------------------------------------------------------
VOICE_DIM:  int = 1280           # Whisper large-v3
TRAJ_DIM:   int = 14 * 128      # MAE encoder output flattened
JOINT_DIM:  int = 1024

# ---------------------------------------------------------------------------
# Baseline checkpoint paths (arch 0 — already trained)
# ---------------------------------------------------------------------------
BASELINE_CONTRASTIVE_CKPT: Path = _ROOT / "checkpoints/contrastive/best.pt"
BASELINE_BIJECTIVE_CKPT:   Path = _ROOT / "checkpoints/bijective/best.pt"

# ---------------------------------------------------------------------------
# Ablation checkpoint / results dirs
# ---------------------------------------------------------------------------
CKPT_DIR:    Path = _ROOT / "checkpoints/ablation"
RESULTS_DIR: Path = _ROOT / "results/ablation"

ARCH1_CKPT_DIR:    Path = CKPT_DIR    / "arch1_realnvp_contrastive"
ARCH1_RESULTS_DIR: Path = RESULTS_DIR / "arch1_realnvp_contrastive"

ARCH2_CKPT_DIR:    Path = CKPT_DIR    / "arch2_single_realnvp"
ARCH2_RESULTS_DIR: Path = RESULTS_DIR / "arch2_single_realnvp"

EVAL_RESULTS_DIR: Path = RESULTS_DIR / "comparison"

# ---------------------------------------------------------------------------
# RealNVP architecture
#
# Arch 1 (two RealNVPs replacing the FFNN projectors):
#   hidden_dims=[256, 256], 8 blocks → ~4.5 M (voice, model_dim=1280)
#                                     and ~6.1 M (traj,  model_dim=1792)
#
# Arch 2 (single global RealNVP, traj(1792) ↔ voice(1280)):
#   One network replaces two, so it must hold ≈ 4.5+6.1=10.6 M params.
#   Flows benefit from depth: same hidden_dims=[256,256] but 14 blocks → ~10.6 M.
# ---------------------------------------------------------------------------
N_BLOCKS:     int       = 8
HIDDEN_DIMS:  list[int] = [256, 256]  # arch 1 — voice & traj NVP
USE_ACTNORM:  bool      = True
USE_TANH:     bool      = True
SCALE_FACTOR: float     = 1.0
SHIFT_FACTOR: float     = 0.0

# Arch 2 — single global RealNVP (deeper rather than wider to suit normalizing flows:
# 14 blocks × same [256,256] conditioners ≈ 10.6 M ≈ sum of the two arch-1 NVPs)
ARCH2_N_BLOCKS:    int       = 14
ARCH2_HIDDEN_DIMS: list[int] = [256, 256]

# ---------------------------------------------------------------------------
# Training — Arch 1 (RealNVP contrastive, InfoNCE)
# ---------------------------------------------------------------------------
ARCH1_EPOCHS:    int   = 500
ARCH1_BATCH_SIZE: int  = 2048
ARCH1_LR:        float = 1e-4
ARCH1_WEIGHT_DECAY: float = 1e-4
ARCH1_GRAD_CLIP: float = 1.0
ARCH1_VAL_FRAC:  float = 0.10
ARCH1_TEMPERATURE_INIT: float = 0.07
ARCH1_LR_FACTOR:   float = 0.5
ARCH1_LR_PATIENCE: int   = 7
ARCH1_LR_MIN:      float = 1e-6
ARCH1_ES_PATIENCE: int   = 20

# ---------------------------------------------------------------------------
# Training — Arch 2 (single RealNVP, reconstruction)
# ---------------------------------------------------------------------------
ARCH2_EPOCHS:    int   = 500
ARCH2_BATCH_SIZE: int  = 4096
ARCH2_LR:        float = 1e-4
ARCH2_WEIGHT_DECAY: float = 1e-4
ARCH2_GRAD_CLIP: float = 1.0
ARCH2_VAL_FRAC:  float = 0.10
ARCH2_LR_FACTOR:   float = 0.5
ARCH2_LR_PATIENCE: int   = 7
ARCH2_LR_MIN:      float = 1e-6
ARCH2_ES_PATIENCE: int   = 20

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
SEED: int = 42
