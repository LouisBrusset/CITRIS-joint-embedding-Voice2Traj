from pathlib import Path


class ConfigProj:
    # ── Input: embedding files produced by the inference pipeline ─────────────
    EMBEDDINGS_DIR = Path("D:/joint_dataset_voice_embedding/")

    # Must match the inference config values used to produce the files
    #MODEL: str = "wav2vec2"       # "wav2vec2" | "whisper"
    MODEL: str = "whisper"       # "wav2vec2" | "whisper"
    TIME_MEAN_POOL: bool = True

    TOWER_NAMES = [
        "knuq_gnd_twr",
        "koak_del_gnd_twr",
        "koak_norcal_app",
        "ksfo_del_gnd_alt__twr_alt__2",
        "ksfo_koak_norcal_dep",
        "ksfo_norcal_app2_l",
        "ksjc_del_gnd",
        "ksjc_twr2",
    ]

    # ── Output ─────────────────────────────────────────────────────────────────
    OUTPUT_DIR = Path(__file__).resolve().parents[3] / "results" / "voice_features_projections"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── UMAP hyperparameters ───────────────────────────────────────────────────
    UMAP_N_NEIGHBORS: int = 15
    UMAP_MIN_DIST: float = 0.1
    UMAP_METRIC: str = "cosine"
    UMAP_RANDOM_STATE: int = 42

    # ── Helpers ────────────────────────────────────────────────────────────────
    @classmethod
    def _pool_tag(cls) -> str:
        return "meanpooled" if cls.TIME_MEAN_POOL else "nomeanpool"

    @classmethod
    def embedding_path(cls, tower: str) -> Path:
        return cls.EMBEDDINGS_DIR / f"{tower}_embeddings_{cls.MODEL}_{cls._pool_tag()}.h5"

    @classmethod
    def projection_output_path(cls) -> Path:
        return cls.OUTPUT_DIR / f"umap_{cls.MODEL}_{cls._pool_tag()}.npz"


config_proj = ConfigProj()
