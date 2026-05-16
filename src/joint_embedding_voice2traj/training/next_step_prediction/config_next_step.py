from __future__ import annotations
from pathlib import Path


class NextStepConfig:
    # ------------------------------------------------------------------
    # MAE encoder checkpoint (sibling repo)
    # Only needed to recover normalization stats (feature_mean / std).
    # ------------------------------------------------------------------
    _REPO_ROOT = Path(__file__).resolve().parents[4]          # Voice2Traj root
    _MAE_REPO  = _REPO_ROOT.parent / "CITRIS-modern-transformer-encoding"
    MAE_CHECKPOINT: Path = (
        _MAE_REPO / "checkpoints" / "stage1_transformer_opensky_v0" / "best.pt"
    )

    # ------------------------------------------------------------------
    # Contrastive + bijective checkpoints  (used only in evaluate.py)
    # ------------------------------------------------------------------
    CONTRASTIVE_CHECKPOINT: Path = Path("checkpoints/contrastive/best.pt")
    BIJECTIVE_CHECKPOINT:   Path = Path("checkpoints/bijective/best.pt")

    # ------------------------------------------------------------------
    # Pre-computed embedding directories  (output of retrieve_traj_features)
    # ------------------------------------------------------------------
    TRAJ_EMBEDDING_DIR:  Path = Path("D:/joint_dataset_traj_embedding")
    VOICE_EMBEDDING_DIR: Path = Path("D:/joint_dataset_voice_embedding")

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

    # ------------------------------------------------------------------
    # Sequence layout  (must match MAE training)
    # ------------------------------------------------------------------
    N_CONTEXT:   int = 10   # visible timesteps fed to the encoder
    N_FUTURE:    int = 4    # masked / predicted timesteps
    SEQ_LEN:     int = 14   # N_CONTEXT + N_FUTURE
    N_FEATURES:  int = 6    # [lon, lat, alt, vel, track, vrate]
    D_MODEL:     int = 128  # MAE encoder d_model

    # ------------------------------------------------------------------
    # StepPredictor architecture
    # Input : (B, N_FUTURE, D_MODEL) = (B, 4, 128)  flattened to (B, 512)
    # Output: (B, N_FUTURE, N_FEATURES) = (B, 4, 6)  predicted delta z-scores
    # ------------------------------------------------------------------
    HIDDEN_DIMS: list[int] = [512, 256]

    # ------------------------------------------------------------------
    # Embedding dims  (for cross-modal evaluation — must match checkpoints)
    # ------------------------------------------------------------------
    VOICE_MODEL:             str   = "whisper"
    VOICE_DIM:               int   = 1280
    TRAJ_DIM:                int   = 1792   # SEQ_LEN * D_MODEL
    JOINT_DIM:               int   = 1024
    CONTRASTIVE_HIDDEN_DIM:  int   = 2048
    CONTRASTIVE_DROPOUT:     float = 0.2

    # RealNVP architecture  (must match bijective checkpoint)
    NVP_N_BLOCKS:    int       = 8
    NVP_HIDDEN_DIMS: list[int] = [256, 256]
    NVP_USE_ACTNORM: bool      = True
    NVP_USE_TANH:    bool      = True

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    BATCH_SIZE:    int   = 256
    EPOCHS:        int   = 150
    LR:            float = 1e-3
    WEIGHT_DECAY:  float = 1e-4
    GRAD_CLIP:     float = 1.0
    VAL_FRACTION:  float = 0.1
    SEED:          int   = 42

    # Callbacks
    EARLY_STOPPING_PATIENCE: int   = 20
    LR_PATIENCE:             int   = 7
    LR_FACTOR:               float = 0.5
    LR_MIN:                  float = 1e-6

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    RESULTS_DIR:    Path = Path("results/next_step_prediction")
    CHECKPOINT_DIR: Path = Path("checkpoints/next_step")

    # Visualisation
    PLOT_EVERY:      int = 10    # save intermediate plots every N epochs
    N_VIZ_SAMPLES:   int = 6    # trajectory examples shown in plots
