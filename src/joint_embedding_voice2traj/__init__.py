"""Public package API for joint_embedding_voice2traj.

This module exposes the main model classes at package level so external code can
import them directly with statements such as:

	from joint_embedding_voice2traj import xLSTM, RealNVP1D, ATCTranscriptor

Imports are resolved lazily to avoid loading heavy optional dependencies until a
public symbol is actually requested.
"""

from importlib import import_module

__version__ = "0.1.0"

_EXPORTS = {
    "FFNN": (
        "joint_embedding_voice2traj.model.ffnn_contrastive",
        "FFNN",
    ),
    "InfoNCELoss": (
        "joint_embedding_voice2traj.model.ffnn_contrastive",
        "InfoNCELoss",
    ),
    "PairDataset": (
        "joint_embedding_voice2traj.model.ffnn_contrastive",
        "PairDataset",
    ),
    "LSTMPredictor": (
        "joint_embedding_voice2traj.model.lstm_normal",
        "LSTMPredictor",
    ),
    "TimeSeriesDataset": (
        "joint_embedding_voice2traj.model.lstm_normal",
        "TimeSeriesDataset",
    ),
    "pad_collate": (
        "joint_embedding_voice2traj.model.lstm_normal",
        "pad_collate",
    ),
    "ConditionerMLP": (
        "joint_embedding_voice2traj.model.real_nvp",
        "ConditionerMLP",
    ),
    "AffineCoupling1D": (
        "joint_embedding_voice2traj.model.real_nvp",
        "AffineCoupling1D",
    ),
    "ActNorm1D": (
        "joint_embedding_voice2traj.model.real_nvp",
        "ActNorm1D",
    ),
    "RealNVP1D": (
        "joint_embedding_voice2traj.model.real_nvp",
        "RealNVP1D",
    ),
    "BijectiveReconstructionLoss": (
        "joint_embedding_voice2traj.model.real_nvp",
        "BijectiveReconstructionLoss",
    ),
    "GaussianPriorLoss": (
        "joint_embedding_voice2traj.model.real_nvp",
        "GaussianPriorLoss",
    ),
    "ATCEncoder": (
        "joint_embedding_voice2traj.model.wav2vect",
        "ATCEncoder",
    ),
    "ATCDecoder": (
        "joint_embedding_voice2traj.model.wav2vect",
        "ATCDecoder",
    ),
    "ATCTranscriptor": (
        "joint_embedding_voice2traj.model.wav2vect",
        "ATCTranscriptor",
    ),
    "BlockDiagonal": (
        "joint_embedding_voice2traj.model.x_lstm",
        "BlockDiagonal",
    ),
    "sLSTMCell": (
        "joint_embedding_voice2traj.model.x_lstm",
        "sLSTMCell",
    ),
    "mLSTMCell": (
        "joint_embedding_voice2traj.model.x_lstm",
        "mLSTMCell",
    ),
    "xLSTMBlock": (
        "joint_embedding_voice2traj.model.x_lstm",
        "xLSTMBlock",
    ),
    "xLSTM": (
        "joint_embedding_voice2traj.model.x_lstm",
        "xLSTM",
    ),
    "TrajectoryMSELoss": (
        "joint_embedding_voice2traj.model.x_lstm",
        "TrajectoryMSELoss",
    ),
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str):
    """Resolve public symbols lazily on first access."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, symbol_name = _EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, symbol_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose lazy public symbols in interactive environments."""
    return sorted(set(globals()) | set(__all__))
