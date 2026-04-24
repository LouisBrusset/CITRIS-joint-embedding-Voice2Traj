from __future__ import annotations
from pathlib import Path


class ContrastiveConfig:
    # ------------------------------------------------------------------
    # Data paths
    # ------------------------------------------------------------------
    VOICE_EMBEDDING_DIR: Path = Path("D:/joint_dataset_voice_embedding")
    TRAJ_EMBEDDING_DIR:  Path = Path("D:/joint_dataset_traj_embedding")
    RESULTS_DIR:         Path = Path("results/contrastive_training")
    CHECKPOINT_DIR:      Path = Path("checkpoints/contrastive")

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
    # Voice encoder choice
    # "whisper"   -> voice_dim = 1280
    # "wav2vec2"  -> voice_dim = 1024
    # ------------------------------------------------------------------
    VOICE_MODEL: str = "whisper"
    #VOICE_MODEL: str = "wav2vec2"
    VOICE_DIM:   int = 1280 if VOICE_MODEL == "whisper" else 1024

    # ------------------------------------------------------------------
    # Trajectory encoder dims  (14 timesteps × 128 d_model)
    # ------------------------------------------------------------------
    TRAJ_SEQ_LEN: int = 14
    TRAJ_D_MODEL: int = 128
    TRAJ_DIM:     int = TRAJ_SEQ_LEN * TRAJ_D_MODEL   # 1792

    # ------------------------------------------------------------------
    # Projector architecture
    #   voice  : VOICE_DIM  -> HIDDEN_DIM -> JOINT_DIM
    #   traj   : TRAJ_DIM   -> HIDDEN_DIM -> JOINT_DIM
    # ------------------------------------------------------------------
    HIDDEN_DIM: int   = 4096
    JOINT_DIM:  int   = 2048
    DROPOUT:    float = 0.2

    # ------------------------------------------------------------------
    # InfoNCE loss
    # ------------------------------------------------------------------
    TEMPERATURE_INIT: float = 0.07   # initial τ; learned during training

    # ------------------------------------------------------------------
    # Optimisation
    # ------------------------------------------------------------------
    BATCH_SIZE:    int   = 512
    EPOCHS:        int   = 300
    LR:            float = 1e-4
    WEIGHT_DECAY:  float = 1e-4
    GRAD_CLIP:     float = 1.0
    SEED:          int   = 42
    VAL_FRACTION:  float = 0.1

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    EARLY_STOPPING_PATIENCE: int   = 15
    LR_PATIENCE:             int   = 7
    LR_FACTOR:               float = 0.5
    LR_MIN:                  float = 1e-6

    # ------------------------------------------------------------------
    # Plotting & checkpointing
    # ------------------------------------------------------------------
    PLOT_EVERY: int = 10   # save an intermediate loss plot every N epochs
