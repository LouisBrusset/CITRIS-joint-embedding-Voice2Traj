from __future__ import annotations
from pathlib import Path

# Repo root: src/joint_embedding_voice2traj/training/next_sentence_prediction/ → ../../../../
_ROOT = Path(__file__).resolve().parents[4]


class NSPConfig:
    # ------------------------------------------------------------------
    # Data paths
    # ------------------------------------------------------------------
    VOICE_EMBEDDING_DIR: Path = Path("D:/joint_dataset_voice_embedding")
    TRAJ_EMBEDDING_DIR: Path = Path("D:/joint_dataset_traj_embedding")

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

    # Voice encoder used during embedding (must match the H5 files)
    VOICE_MODEL: str = "whisper"

    # ------------------------------------------------------------------
    # Checkpoint paths
    # ------------------------------------------------------------------
    CONTRASTIVE_CHECKPOINT: Path = _ROOT / "checkpoints/contrastive/best.pt"
    BIJECTIVE_CHECKPOINT: Path = _ROOT / "checkpoints/bijective/best.pt"

    # ------------------------------------------------------------------
    # Embedding dimensions  (must match the trained checkpoints)
    # ------------------------------------------------------------------
    VOICE_DIM: int = 1280          # Whisper large-v3 d_model
    TRAJ_SEQ_LEN: int = 14
    TRAJ_D_MODEL: int = 128
    TRAJ_DIM: int = TRAJ_SEQ_LEN * TRAJ_D_MODEL   # 1792
    JOINT_DIM: int = 2048

    # ------------------------------------------------------------------
    # Contrastive projector architecture  (must match best.pt)
    # ------------------------------------------------------------------
    HIDDEN_DIM: int = 4096
    DROPOUT: float = 0.2

    # ------------------------------------------------------------------
    # RealNVP architecture  (must match bijective best.pt)
    # ------------------------------------------------------------------
    N_BLOCKS: int = 8
    HIDDEN_DIMS: list[int] = [256, 256]
    USE_ACTNORM: bool = True
    USE_TANH: bool = True
    SCALE_FACTOR: float = 1.0
    SHIFT_FACTOR: float = 0.0

    # ------------------------------------------------------------------
    # Lookup table
    # ------------------------------------------------------------------
    LOOKUP_TABLE_PATH: Path = _ROOT / "checkpoints/next_sentence_prediction/lookup_table.npz"

    # ------------------------------------------------------------------
    # kNN retrieval
    # ------------------------------------------------------------------
    # Distance metric used to find the nearest voice embedding in the
    # lookup table.  "cosine" is usually more robust for high-dim spaces;
    # "l2" gives a proper geometric distance.
    DISTANCE_METRIC: str = "cosine"        # "cosine" | "l2"
    TOP_K: int = 1                    # number of nearest neighbours to return

    # ------------------------------------------------------------------
    # Pipeline inference mode
    #
    # True  — encoder + projection head + inverted voice RealNVP:
    #           traj_emb (1792) → FFNN traj proj → joint (2048)
    #                           → voice_realnvp.joint_to_emb → voice (1280)
    #
    # False — double RealNVP (bypass FFNN projectors):
    #           traj_emb (1792) → traj_realnvp.emb_to_joint → joint (2048)
    #                           → voice_realnvp.joint_to_emb → voice (1280)
    # ------------------------------------------------------------------
    USE_FFNN_PROJ: bool = True
