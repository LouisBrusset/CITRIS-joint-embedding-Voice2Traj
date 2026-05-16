#!/usr/bin/env python3
"""
scripts/count_model_params.py

Summary table of parameter counts for every model in the Voice2Traj pipeline.

Usage:
    uv run python scripts/count_model_params.py           # local models only (fast)
    uv run python scripts/count_model_params.py --remote  # also load HuggingFace models
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_state_dict(sd: dict) -> int:
    return sum(v.numel() for v in sd.values())


def fmt(n: int | None) -> str:
    if n is None:
        return "N/A"
    if n >= 1_000_000_000:
        return f"{n / 1e9:.3f} B"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f} M"
    if n >= 1_000:
        return f"{n / 1e3:.1f} K"
    return str(n)


# ---------------------------------------------------------------------------
# External models
# Known counts from official model cards / papers (full model, encoder+decoder
# where applicable).  Used as fallback when --remote is not requested.
# ---------------------------------------------------------------------------

# openai/whisper-large-v3  (encoder + decoder, transformer)
WHISPER_LARGE_V3_KNOWN: int = 1_543_714_816

# facebook/wav2vec2-large-960h  (CNN feature extractor + transformer encoder)
WAV2VEC2_LARGE_KNOWN: int = 316_619_776


def _load_whisper(remote: bool) -> tuple[int | None, str]:
    if remote:
        try:
            from transformers import WhisperModel
            m = WhisperModel.from_pretrained("openai/whisper-large-v3")
            return count_params(m), "measured"
        except Exception as exc:
            print(f"  [warn] Could not load Whisper from HuggingFace: {exc}", file=sys.stderr)
        try:
            import whisper
            m = whisper.load_model("large-v3", device="cpu")
            return count_params(m), "measured"
        except Exception as exc:
            print(f"  [warn] Could not load Whisper via openai-whisper: {exc}", file=sys.stderr)
    return WHISPER_LARGE_V3_KNOWN, "known (model card)"


def _load_wav2vec2(remote: bool) -> tuple[int | None, str]:
    if remote:
        try:
            from transformers import Wav2Vec2Model
            m = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-960h")
            return count_params(m), "measured"
        except Exception as exc:
            print(f"  [warn] Could not load wav2vec2 from HuggingFace: {exc}", file=sys.stderr)
    return WAV2VEC2_LARGE_KNOWN, "known (model card)"


def _load_mae() -> tuple[int | None, str]:
    """
    Try to count MAE parameters from a saved checkpoint.
    The checkpoint lives in the CITRIS-modern-transformer-encoding sibling repo
    and is not committed here — only its precomputed embeddings are used.
    """
    candidates = [
        ROOT / "checkpoints" / "stage1_transformer_opensky_v0" / "best.pt",
        ROOT.parent / "CITRIS-modern-transformer-encoding" / "checkpoints" / "stage1_lstm_opensky_v0" / "best.pt",
        ROOT.parent / "CITRIS-modern-transformer-encoding" / "checkpoints" / "best.pt",
    ]
    for ckpt_path in candidates:
        if not ckpt_path.exists():
            continue
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            for key in ("model_state_dict", "state_dict", "model"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    return count_state_dict(ckpt[key]), f"measured ({ckpt_path.name})"
            # Flat state dict
            if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                return count_state_dict(ckpt), f"measured ({ckpt_path.name})"
        except Exception as exc:
            print(f"  [warn] Could not parse MAE checkpoint {ckpt_path}: {exc}", file=sys.stderr)
    return None, "checkpoint not found"


# ---------------------------------------------------------------------------
# Local (trainable) models — instantiated from their configs
# ---------------------------------------------------------------------------

def _ffnn_contrastive() -> tuple[int, str]:
    from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN, InfoNCELoss
    from joint_embedding_voice2traj.training.contrastive_learning.config_contrastive import (
        ContrastiveConfig as cfg,
    )

    voice_proj = FFNN(cfg.VOICE_DIM, cfg.JOINT_DIM, [cfg.HIDDEN_DIM], dropout=cfg.DROPOUT)
    traj_proj  = FFNN(cfg.TRAJ_DIM,  cfg.JOINT_DIM, [cfg.HIDDEN_DIM], dropout=cfg.DROPOUT)
    criterion  = InfoNCELoss(cfg.TEMPERATURE_INIT, learnable=True)

    n = count_params(voice_proj) + count_params(traj_proj) + count_params(criterion)
    detail = (
        f"voice FFNN ({cfg.VOICE_DIM}->{cfg.HIDDEN_DIM}->{cfg.JOINT_DIM}): {fmt(count_params(voice_proj))}"
        f" | traj FFNN ({cfg.TRAJ_DIM}->{cfg.HIDDEN_DIM}->{cfg.JOINT_DIM}): {fmt(count_params(traj_proj))}"
        f" | InfoNCE tau: 1"
    )
    return n, detail


def _bijective_realnvp() -> tuple[int, str]:
    from joint_embedding_voice2traj.model.real_nvp import DirectionalRealNVP
    from joint_embedding_voice2traj.training.bijective_learning.config_bijective import (
        BijectiveConfig as cfg,
    )

    kw = dict(
        n_blocks=cfg.N_BLOCKS, hidden_dims=cfg.HIDDEN_DIMS,
        use_actnorm=cfg.USE_ACTNORM, use_tanh=cfg.USE_TANH,
        scale_factor=cfg.SCALE_FACTOR, shift_factor=cfg.SHIFT_FACTOR,
    )
    voice_nvp = DirectionalRealNVP(joint_dim=cfg.JOINT_DIM, emb_dim=cfg.VOICE_DIM, **kw)
    traj_nvp  = DirectionalRealNVP(joint_dim=cfg.JOINT_DIM, emb_dim=cfg.TRAJ_DIM,  **kw)

    nv, nt = count_params(voice_nvp), count_params(traj_nvp)
    detail = (
        f"voice NVP (model_dim={voice_nvp.model_dim}, {cfg.N_BLOCKS} blocks): {fmt(nv)}"
        f" | traj NVP (model_dim={traj_nvp.model_dim}, {cfg.N_BLOCKS} blocks): {fmt(nt)}"
    )
    return nv + nt, detail


def _arch1_realnvp_contrastive() -> tuple[int, str]:
    from joint_embedding_voice2traj.model.ffnn_contrastive import InfoNCELoss
    from joint_embedding_voice2traj.model.real_nvp import RealNVP1D
    import joint_embedding_voice2traj.training.ablation_study.config_ablation as cfg

    # ForwardRealNVP wraps RealNVP1D(dim_a=emb_dim, dim_b=joint_dim)
    kw = dict(
        n_blocks=cfg.N_BLOCKS, hidden_dims=cfg.HIDDEN_DIMS,
        use_actnorm=cfg.USE_ACTNORM, use_tanh=cfg.USE_TANH,
        scale_factor=cfg.SCALE_FACTOR, shift_factor=cfg.SHIFT_FACTOR,
    )
    voice_nvp = RealNVP1D(dim_a=cfg.VOICE_DIM, dim_b=cfg.JOINT_DIM, **kw)
    traj_nvp  = RealNVP1D(dim_a=cfg.TRAJ_DIM,  dim_b=cfg.JOINT_DIM, **kw)
    criterion = InfoNCELoss(cfg.ARCH1_TEMPERATURE_INIT, learnable=True)

    nv, nt = count_params(voice_nvp), count_params(traj_nvp)
    detail = (
        f"voice NVP (model_dim={voice_nvp.model_dim}, {cfg.N_BLOCKS} blocks): {fmt(nv)}"
        f" | traj NVP (model_dim={traj_nvp.model_dim}, {cfg.N_BLOCKS} blocks): {fmt(nt)}"
        f" | InfoNCE tau: 1"
    )
    return nv + nt + count_params(criterion), detail


def _arch2_realnvp_direct() -> tuple[int, str]:
    from joint_embedding_voice2traj.model.real_nvp import DirectionalRealNVP
    import joint_embedding_voice2traj.training.ablation_study.config_ablation as cfg

    nvp = DirectionalRealNVP(
        joint_dim=cfg.TRAJ_DIM,
        emb_dim=cfg.VOICE_DIM,
        n_blocks=cfg.ARCH2_N_BLOCKS,
        hidden_dims=cfg.ARCH2_HIDDEN_DIMS,
        use_actnorm=cfg.USE_ACTNORM,
        use_tanh=cfg.USE_TANH,
        scale_factor=cfg.SCALE_FACTOR,
        shift_factor=cfg.SHIFT_FACTOR,
    )
    n = count_params(nvp)
    detail = f"single NVP (model_dim={nvp.model_dim}, {cfg.ARCH2_N_BLOCKS} blocks): {fmt(n)}"
    return n, detail


# ---------------------------------------------------------------------------
# Table printing
# ---------------------------------------------------------------------------

def print_table(rows: list[tuple[str, str, int | None, str, str]]) -> None:
    # rows: (name, category, n_params, source, detail)
    COL_NAME  = max(len(r[0]) for r in rows) + 2
    COL_CAT   = max(len(r[1]) for r in rows) + 2
    COL_N     = 12
    COL_SRC   = max(len(r[3]) for r in rows) + 2

    total_w = COL_NAME + COL_CAT + COL_N + COL_SRC + 6
    sep = "-" * total_w

    header = (
        f"{'Model':<{COL_NAME}}"
        f"{'Category':<{COL_CAT}}"
        f"{'Parameters':>{COL_N}}"
        f"  {'Source':<{COL_SRC}}"
    )

    print()
    print(sep)
    print(header)
    print(sep)

    for name, cat, n, src, _detail in rows:
        print(
            f"{name:<{COL_NAME}}"
            f"{cat:<{COL_CAT}}"
            f"{fmt(n):>{COL_N}}"
            f"  {src:<{COL_SRC}}"
        )

    print(sep)
    print()

    # Verbose breakdown
    print("Breakdown:")
    for name, _cat, n, _src, detail in rows:
        if detail:
            print(f"  {name}: {detail}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Count model parameters.")
    parser.add_argument(
        "--remote", action="store_true",
        help="Download and measure Whisper / wav2vec2 from HuggingFace (slow, requires internet).",
    )
    args = parser.parse_args()

    if args.remote:
        print("Loading remote models from HuggingFace (this may take a while)...\n")

    whisper_n,  whisper_src  = _load_whisper(args.remote)
    wav2vec2_n, wav2vec2_src = _load_wav2vec2(args.remote)
    mae_n,      mae_src      = _load_mae()

    ffnn_n,   ffnn_detail   = _ffnn_contrastive()
    bij_n,    bij_detail    = _bijective_realnvp()
    arch1_n,  arch1_detail  = _arch1_realnvp_contrastive()
    arch2_n,  arch2_detail  = _arch2_realnvp_direct()

    rows = [
        # (display name, category, n_params, source, detail)
        (
            "Whisper large-v3",
            "Voice encoder",
            whisper_n,
            whisper_src,
            "full model (encoder + decoder)",
        ),
        (
            "wav2vec2-large-960h",
            "Voice encoder",
            wav2vec2_n,
            wav2vec2_src,
            "CNN feature extractor + transformer encoder",
        ),
        (
            "Traj. Masked AutoEncoder",
            "Traj. encoder",
            mae_n,
            mae_src,
            "d_model=128, seq_len=14, precomputed embeddings used",
        ),
        (
            "FFNN (contrastive)",
            "Joint projectors",
            ffnn_n,
            "measured",
            ffnn_detail,
        ),
        (
            "RealNVP (bijective)",
            "Joint projectors",
            bij_n,
            "measured",
            bij_detail,
        ),
        (
            "RealNVP + InfoNCE (ablation arch 1)",
            "Ablation",
            arch1_n,
            "measured",
            arch1_detail,
        ),
        (
            "RealNVP direct (ablation arch 2)",
            "Ablation",
            arch2_n,
            "measured",
            arch2_detail,
        ),
    ]

    print_table(rows)


if __name__ == "__main__":
    main()
