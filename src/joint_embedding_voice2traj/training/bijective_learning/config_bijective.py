from __future__ import annotations
from pathlib import Path


class BijectiveConfig:
    # ------------------------------------------------------------------
    # Data paths
    # ------------------------------------------------------------------
    VOICE_EMBEDDING_DIR: Path = Path("D:/joint_dataset_voice_embedding")
    TRAJ_EMBEDDING_DIR:  Path = Path("D:/joint_dataset_traj_embedding")
    CONTRASTIVE_CHECKPOINT: Path = Path("checkpoints/contrastive/best.pt")
    RESULTS_DIR:  Path = Path("results/bijective_training")
    CHECKPOINT_DIR: Path = Path("checkpoints/bijective")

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
    # Embedding dimensions  (must match the contrastive checkpoint)
    # ------------------------------------------------------------------
    VOICE_MODEL: str = "whisper"
    VOICE_DIM:   int = 1280          # Whisper embedding dim
    TRAJ_SEQ_LEN: int = 14
    TRAJ_D_MODEL: int = 128
    TRAJ_DIM:    int = 1792          # 14 × 128
    JOINT_DIM:   int = 2048          # contrastive joint embedding dim

    # Contrastive projector architecture — must match the saved best.pt
    CONTRASTIVE_HIDDEN_DIM: int   = 4096
    CONTRASTIVE_DROPOUT:    float = 0.2

    # ------------------------------------------------------------------
    # Synthetic data generation (meshgrid-like coverage of embedding space)
    #
    # Strategy:
    #   1. Uniform random sampling within the per-dimension [min, max] of
    #      the real embeddings (covers the full bounding box uniformly).
    #   2. Gaussian noise around randomly drawn real samples (denser near
    #      the data manifold, realistic augmentation).
    #
    # The FFNN projects every synthetic input → joint space to produce
    # supervised (embedding, joint_embedding) pairs for the RealNVP.
    # ------------------------------------------------------------------
    N_SYNTHETIC_UNIFORM: int   = 20_000   # uniform draws in bounding box
    N_SYNTHETIC_NOISE:   int   = 20_000   # noise-augmented real samples
    NOISE_STD_FACTOR:    float = 0.5      # std = factor × per-dim std of real data
    SYNTH_BATCH_SIZE:    int   = 2048     # FFNN batch size for synthetic inference

    # ------------------------------------------------------------------
    # RealNVP architecture
    #
    # Direction: LARGE (joint) → SMALL (embedding), i.e. dim_a = JOINT_DIM.
    #
    # Why: the flow always works at model_dim = max(dim_a, dim_b) = JOINT_DIM.
    # The smaller space is zero-padded to reach model_dim.  Placing the zeros
    # on the OUTPUT side (dim_b) is better than on the INPUT side (dim_a)
    # because coupling-layer conditioners then receive a fully informative
    # input vector instead of one cluttered with uninformative zeros.
    #
    #   voice_realnvp : dim_a=JOINT_DIM(2048) → dim_b=VOICE_DIM(1280)
    #                   forward_a_to_b : joint → voice  (pad_b = 768)
    #                   forward_b_to_a : voice → joint  ← used for inference
    #   traj_realnvp  : dim_a=JOINT_DIM(2048) → dim_b=TRAJ_DIM(1792)
    #                   forward_a_to_b : joint → traj   (pad_b = 256)
    #                   forward_b_to_a : traj  → joint  ← used for inference
    # ------------------------------------------------------------------
    N_BLOCKS:     int        = 8           # coupling layers (must be even)
    HIDDEN_DIMS:  list[int]  = [256, 256]  # conditioner MLP hidden dims
    USE_ACTNORM:  bool       = True
    USE_TANH:     bool       = True
    SCALE_FACTOR: float      = 1.0
    SHIFT_FACTOR: float      = 0.0

    # ------------------------------------------------------------------
    # Loss weights
    #
    # Bijective reconstruction loss per modality:
    #   L_recon = λ_fwd * MSE(emb → joint_pred, joint_target)
    #           + λ_bwd * MSE(joint → emb_pred, emb_target)
    #
    # Cross-modal alignment loss (only on real paired samples):
    #   L_cross = MSE(voice_realnvp(voice_emb), traj_realnvp(traj_emb))
    #
    # This cross-modal term forces both RealNVPs to agree in the joint space
    # for matched (voice, trajectory) pairs, making voice → joint → traj
    # translation coherent at inference time.  Without it the two models
    # can converge to disjoint regions of the joint space.
    # ------------------------------------------------------------------
    LAMBDA_FORWARD:  float = 0.5
    LAMBDA_BACKWARD: float = 0.5
    LAMBDA_CROSS:    float = 0.1      # set to 0.0 to disable cross-modal term
    USE_CROSS_MODAL_LOSS: bool = True

    # ------------------------------------------------------------------
    # Optimisation
    # ------------------------------------------------------------------
    BATCH_SIZE:   int   = 256
    EPOCHS:       int   = 200
    LR:           float = 1e-4
    WEIGHT_DECAY: float = 1e-4
    GRAD_CLIP:    float = 1.0
    SEED:         int   = 42
    VAL_FRACTION: float = 0.1

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    EARLY_STOPPING_PATIENCE: int   = 20
    LR_PATIENCE:             int   = 7
    LR_FACTOR:               float = 0.5
    LR_MIN:                  float = 1e-6

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------
    PLOT_EVERY:     int = 10    # save intermediate loss plot every N epochs
    N_VIZ_SAMPLES:  int = 2000  # samples shown in scatter / UMAP plots
