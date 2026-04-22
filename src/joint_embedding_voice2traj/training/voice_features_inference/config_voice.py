from pathlib import Path


class Config:
    # Tower names matching INPUT_DIR subdirectory names
    TOWER_NAMES_LIST = [
        "knuq_gnd_twr",
        "koak_del_gnd_twr",
        "koak_norcal_app",
        "ksfo_del_gnd_alt__twr_alt__2",
        "ksfo_koak_norcal_dep",
        "ksfo_norcal_app2_l",
        "ksjc_del_gnd",
        "ksjc_twr2",
    ]

    # Paths
    ROOT_DIR = Path(__file__).parent.parent.parent.parent.parent
    BASE_DIR = Path(__file__).parent
    INPUT_DIR = Path("D:/joint_dataset_voice_traj_v2/")
    DATATRAJECTORY_DIR = Path("D:/dataset_joint_voice_trajectory_v1/adsb")
    OUTPUT_DIR = ROOT_DIR / "results" / "voice_features_inference"
    TEMP_DIR = OUTPUT_DIR / "temp"
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # Audio parameters
    SAMPLE_RATE: int = 16_000
    MAX_AUDIO_DURATION_S: float = 30.0
    MAX_AUDIO_SAMPLES: int = int(MAX_AUDIO_DURATION_S * SAMPLE_RATE)  # 480 000

    # Model selection: "wav2vec2" or "whisper"
    MODEL: str = "wav2vec2"

    # Wav2Vec2 settings
    WAV2VEC_MODEL_ID: str = "Jzuluaga/wav2vec2-xls-r-300m-en-atc-uwb-atcc-and-atcosim"
    WAV2VEC_EMBEDDING_DIM: int = 1024
    # T_fixed for 30 s at 16 kHz through the Wav2Vec2 CNN (stride product ≈ 320)
    WAV2VEC_T_FIXED: int = 1499

    # Whisper settings
    WHISPER_MODEL_ID: str = "openai/whisper-large-v3"
    WHISPER_BACKEND: str = "faster-whisper"  # "faster-whisper" | "huggingface"
    WHISPER_EMBEDDING_DIM: int = 1280
    WHISPER_T_FIXED: int = 1500              # always fixed by Whisper's STFT

    # Inference
    BATCH_SIZE: int = 8
    SAVE_INTERMEDIATE: bool = True

    @classmethod
    def output_path(cls, tower: str) -> Path:
        return cls.OUTPUT_DIR / f"{tower}_embeddings_{cls.MODEL}.h5"


config = Config()
