"""
evaluate.py — Evaluate next-step trajectory prediction on all inference paths.

Three paths are compared:

PATH A — MAE recon_head (zero-shot baseline)
---------------------------------------------
  Pre-computed MAE encoder reps (B, 4, 128)
      -> mae.recon_head  (already trained during stage-1 MAE, no fine-tuning)
      -> predicted deltas (B, 4, 6)
  This is the OPTIMAL baseline for the direct-trajectory path.

PATH B_zeroshot — cross-modal, MAE recon_head
----------------------------------------------
  voice_emb (1280D) -> FFNN -> joint (2048D)
      -> RealNVP.joint_to_emb() -> traj_latent (1792D)
      -> reshape (14, 128) -> [:, 10:, :] (4, 128)
      -> mae.recon_head   (distribution shift expected)

PATH B — cross-modal, StepPredictor (fine-tuned)
-------------------------------------------------
  Same voice pipeline -> trained StepPredictor
  (only available after running training.py)

Run:
    uv run python -m joint_embedding_voice2traj.training.next_step_prediction.evaluate

Outputs (RESULTS_DIR/plots/)
------------------------------
  01_step_mse_bar.png
  02_feature_mse_bar.png
  03_mse_heatmaps.png
  04_error_boxplots.png
  05_error_cdf.png
  06_error_violin.png
  07_scatter_pred_actual.png
  08_r2_bar.png
  09_error_histograms.png
  10_average_trajectory.png
  11_cumulative_raw_error.png
  12_latlon_scatter.png
  13_sample_trajectories.png
  14_summary_table.png
  15_metrics_summary.csv
  path_a_metrics.json
  path_b_zeroshot_metrics.json
  path_b_metrics.json          (if StepPredictor checkpoint exists)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

from joint_embedding_voice2traj.training.next_step_prediction.config_next_step import NextStepConfig
from joint_embedding_voice2traj.training.next_step_prediction.dataset import (
    NextStepDataset,
    _to_delta_zscores,
    _load_mae_norm_stats,
)
from joint_embedding_voice2traj.training.next_step_prediction.model import StepPredictor
from joint_embedding_voice2traj.training.next_step_prediction.plots import (
    PathResult,
    make_all_eval_plots,
)
from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN
from joint_embedding_voice2traj.model.real_nvp import DirectionalRealNVP


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def _add_mae_repo_to_path(cfg) -> None:
    mae_repo = str(cfg._MAE_REPO)
    if mae_repo not in sys.path:
        sys.path.insert(0, mae_repo)


def load_mae_model(cfg, device: torch.device):
    _add_mae_repo_to_path(cfg)
    from models.mae.transformer import TrajectoryMAE  # type: ignore[import]
    ckpt    = torch.load(cfg.MAE_CHECKPOINT, map_location="cpu", weights_only=False)
    mae_cfg = ckpt["config"]
    model   = TrajectoryMAE(
        d_model  = mae_cfg["d_model"],
        n_heads  = mae_cfg.get("n_heads", 4),
        n_layers = mae_cfg["n_layers"],
        seq_len  = mae_cfg.get("seq_len", cfg.SEQ_LEN),
        dropout  = 0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"MAE loaded: {model.n_parameters():,} params")
    return model, mae_cfg


def load_step_predictor(cfg, device: torch.device) -> StepPredictor:
    ckpt_path = cfg.CHECKPOINT_DIR / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"StepPredictor checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    kw   = ckpt.get("model_kwargs", {})
    model = StepPredictor(
        d_model     = kw.get("d_model",    cfg.D_MODEL),
        n_future    = kw.get("n_future",   cfg.N_FUTURE),
        n_features  = kw.get("n_features", cfg.N_FEATURES),
        hidden_dims = cfg.HIDDEN_DIMS,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"StepPredictor loaded (epoch {ckpt['epoch']}, best_val={ckpt['best_val']:.5f})")
    return model


def load_contrastive_projectors(cfg, device: torch.device) -> tuple[nn.Module, nn.Module]:
    ckpt = torch.load(cfg.CONTRASTIVE_CHECKPOINT, map_location=device, weights_only=False)
    voice_proj = FFNN(
        input_dim=cfg.VOICE_DIM, output_dim=cfg.JOINT_DIM,
        hidden_dims=[cfg.CONTRASTIVE_HIDDEN_DIM], dropout=cfg.CONTRASTIVE_DROPOUT,
    ).to(device)
    traj_proj = FFNN(
        input_dim=cfg.TRAJ_DIM, output_dim=cfg.JOINT_DIM,
        hidden_dims=[cfg.CONTRASTIVE_HIDDEN_DIM], dropout=cfg.CONTRASTIVE_DROPOUT,
    ).to(device)
    voice_proj.load_state_dict(ckpt["voice_proj"])
    traj_proj.load_state_dict(ckpt["traj_proj"])
    for proj in (voice_proj, traj_proj):
        proj.eval()
        for p in proj.parameters():
            p.requires_grad_(False)
    return voice_proj, traj_proj


def load_realnvp_models(cfg, device: torch.device) -> tuple[DirectionalRealNVP, DirectionalRealNVP]:
    ckpt = torch.load(cfg.BIJECTIVE_CHECKPOINT, map_location=device, weights_only=False)
    nvp_kw = dict(
        n_blocks    = cfg.NVP_N_BLOCKS,
        hidden_dims = cfg.NVP_HIDDEN_DIMS,
        use_actnorm = cfg.NVP_USE_ACTNORM,
        use_tanh    = cfg.NVP_USE_TANH,
    )
    voice_realnvp = DirectionalRealNVP(
        joint_dim=cfg.JOINT_DIM, emb_dim=cfg.VOICE_DIM, **nvp_kw
    ).to(device)
    traj_realnvp = DirectionalRealNVP(
        joint_dim=cfg.JOINT_DIM, emb_dim=cfg.TRAJ_DIM, **nvp_kw
    ).to(device)
    voice_realnvp.load_state_dict(ckpt["voice_realnvp"])
    traj_realnvp.load_state_dict(ckpt["traj_realnvp"])
    for m in (voice_realnvp, traj_realnvp):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    return voice_realnvp, traj_realnvp


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(pred_deltas: np.ndarray, gt_deltas: np.ndarray) -> dict:
    sq = (pred_deltas - gt_deltas) ** 2
    return {
        "overall_mse":     float(sq.mean()),
        "per_step_mse":    sq.mean(axis=2).mean(axis=0).tolist(),
        "per_feature_mse": sq.mean(axis=1).mean(axis=0).tolist(),
    }


# ---------------------------------------------------------------------------
# PATH A — MAE recon_head on pre-computed encoder reps
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_path_a_mae(
    cfg,
    mae_recon_head: nn.Module,
    dataset:        NextStepDataset,
    device:         torch.device,
    batch_size:     int = 512,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=1)
    all_pred, all_gt, all_last_z, all_last_raw = [], [], [], []
    for enc_reps, target_deltas, last_z, last_raw, *_ in loader:
        pred = mae_recon_head(enc_reps.to(device)).cpu().numpy()
        all_pred.append(pred)
        all_gt.append(target_deltas.numpy())
        all_last_z.append(last_z.numpy())
        all_last_raw.append(last_raw.numpy())
    pred_deltas = np.concatenate(all_pred,     0)
    gt_deltas   = np.concatenate(all_gt,       0)
    last_z      = np.concatenate(all_last_z,   0)
    last_raw    = np.concatenate(all_last_raw, 0)
    return compute_metrics(pred_deltas, gt_deltas), pred_deltas, gt_deltas, last_z, last_raw


# ---------------------------------------------------------------------------
# Load paired voice + traj
# ---------------------------------------------------------------------------

def _load_paired_samples(
    cfg,
    feature_mean: np.ndarray,
    feature_std:  np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    voice_list, enc_list, gt_list, last_z_list, last_raw_list, past_raw_list, transcript_list = (
        [], [], [], [], [], [], []
    )

    for tower in cfg.TOWERS:
        v_path = (
            Path(cfg.VOICE_EMBEDDING_DIR)
            / f"{tower}_embeddings_{cfg.VOICE_MODEL}_meanpooled.h5"
        )
        t_emb_path  = Path(cfg.TRAJ_EMBEDDING_DIR) / tower / "embeddings.npy"
        t_meta_path = Path(cfg.TRAJ_EMBEDDING_DIR) / tower / "metadata.npz"

        if not v_path.exists() or not t_emb_path.exists():
            print(f"  [SKIP] {tower}: missing files")
            continue

        with h5py.File(v_path, "r") as f:
            v_ds: h5py.Dataset    = f["embeddings"]      # type: ignore[assignment]
            i_ds: h5py.Dataset    = f["sample_indices"]  # type: ignore[assignment]
            meta_ds: h5py.Dataset = f["metadata_json"]   # type: ignore[assignment]
            voice_embs    = np.array(v_ds[:], dtype=np.float32)
            voice_indices = np.array(i_ds[:], dtype=int)
            raw_meta      = [meta_ds[i] for i in range(len(voice_embs))]

        embs         = np.load(t_emb_path)
        meta         = np.load(t_meta_path, allow_pickle=True)
        traj_indices = meta["sample_indices"]
        raw_features = meta["raw_features"].astype(np.float32)
        raw_features = np.where(np.isnan(raw_features), 0.0, raw_features)
        deltas_full  = _to_delta_zscores(raw_features, feature_mean, feature_std)
        idx2row = {int(i): r for r, i in enumerate(traj_indices) if int(i) != -1}

        n_before = len(voice_list)
        for v_row, s_idx in enumerate(voice_indices):
            t_row = idx2row.get(int(s_idx))
            if t_row is None:
                continue
            voice_list.append(voice_embs[v_row])
            enc_list.append(embs[t_row, cfg.N_CONTEXT:, :])
            gt_list.append(deltas_full[t_row, cfg.N_CONTEXT:, :])
            z9 = (raw_features[t_row, cfg.N_CONTEXT - 1, :] - feature_mean) / feature_std
            last_z_list.append(z9)
            last_raw_list.append(raw_features[t_row, cfg.N_CONTEXT - 1, :])
            past_raw_list.append(raw_features[t_row, :cfg.N_CONTEXT, :])
            # Transcription from metadata JSON
            try:
                import json as _json
                raw = raw_meta[v_row]
                meta_str = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
                transcript = _json.loads(meta_str).get("transcription_text", "")
            except Exception:
                transcript = ""
            transcript_list.append(transcript)

        print(f"  {tower}: {len(voice_list) - n_before} paired")

    return (
        np.array(voice_list,      dtype=np.float32),
        np.array(enc_list,        dtype=np.float32),
        np.array(gt_list,         dtype=np.float32),
        np.array(last_z_list,     dtype=np.float32),
        np.array(last_raw_list,   dtype=np.float32),
        np.array(past_raw_list,   dtype=np.float32),
        np.array(transcript_list, dtype=object),
    )


# ---------------------------------------------------------------------------
# PATH B — cross-modal prediction helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _voice_to_masked_reps(
    cfg,
    voice_embs:   np.ndarray,
    voice_proj:   nn.Module,
    traj_realnvp: DirectionalRealNVP,
    device:       torch.device,
    batch_size:   int = 256,
) -> np.ndarray:   # (N, 4, D_MODEL)
    out: list[np.ndarray] = []
    N = len(voice_embs)
    for s in range(0, N, batch_size):
        v  = torch.from_numpy(voice_embs[s:s + batch_size]).to(device)
        j  = voice_proj(v)
        tl = traj_realnvp.joint_to_emb(j)
        ts = tl.reshape(-1, cfg.SEQ_LEN, cfg.D_MODEL)
        out.append(ts[:, cfg.N_CONTEXT:, :].cpu().numpy())
    return np.concatenate(out, 0)


@torch.no_grad()
def _apply_head(
    masked_reps: np.ndarray,
    head:        nn.Module,
    device:      torch.device,
    batch_size:  int = 512,
) -> np.ndarray:   # (N, 4, 6)
    out: list[np.ndarray] = []
    for s in range(0, len(masked_reps), batch_size):
        x = torch.from_numpy(masked_reps[s:s + batch_size]).to(device)
        out.append(head(x).cpu().numpy())
    return np.concatenate(out, 0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate(cfg=NextStepConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plots_dir = cfg.RESULTS_DIR / "plots"

    # ---- Shared resources ---------------------------------------------------
    feature_mean, feature_std = _load_mae_norm_stats(cfg.MAE_CHECKPOINT)
    mae_model, _  = load_mae_model(cfg, device)
    mae_recon_head = mae_model.recon_head

    # ---- PATH A: MAE recon_head on direct encoder reps ---------------------
    print("\n=== PATH A: MAE recon_head (zero-shot) ===")
    dataset_a = NextStepDataset(
        towers             = cfg.TOWERS,
        traj_embedding_dir = cfg.TRAJ_EMBEDDING_DIR,
        mae_ckpt_path      = cfg.MAE_CHECKPOINT,
        n_context          = cfg.N_CONTEXT,
        n_future           = cfg.N_FUTURE,
    )
    metrics_a, pred_a, gt_a, last_z_a, last_raw_a = evaluate_path_a_mae(
        cfg, mae_recon_head, dataset_a, device
    )
    print(f"  Overall MSE : {metrics_a['overall_mse']:.5f}")
    (cfg.RESULTS_DIR / "path_a_metrics.json").write_text(json.dumps(metrics_a, indent=2))

    all_paths = [
        PathResult(
            "A: MAE direct", "steelblue",
            pred_a, gt_a, last_z_a, last_raw_a, metrics_a,
            past_raw=dataset_a.past_raw,
        ),
    ]

    # ---- Cross-modal models -------------------------------------------------
    print("\n=== Loading cross-modal models ===")
    try:
        voice_proj, _ = load_contrastive_projectors(cfg, device)
        _, traj_realnvp = load_realnvp_models(cfg, device)

        print("\n=== Loading paired voice+traj samples ===")
        voice_embs, _, gt_b, last_z_b, last_raw_b, past_raw_b, transcripts_b = _load_paired_samples(
            cfg, feature_mean, feature_std
        )
        print(f"  Total paired: {len(voice_embs):,}")

        print("\nRunning voice -> FFNN -> RealNVP -> masked reps ...")
        cm_reps = _voice_to_masked_reps(cfg, voice_embs, voice_proj, traj_realnvp, device)

        # PATH B zero-shot
        print("\n=== PATH B zero-shot: MAE recon_head on cross-modal latents ===")
        pred_b_zs = _apply_head(cm_reps, mae_recon_head, device)
        metrics_b_zs = compute_metrics(pred_b_zs, gt_b)
        print(f"  Overall MSE : {metrics_b_zs['overall_mse']:.5f}")
        (cfg.RESULTS_DIR / "path_b_zeroshot_metrics.json").write_text(
            json.dumps(metrics_b_zs, indent=2)
        )
        all_paths.append(
            PathResult("B: MAE zero-shot", "orange", pred_b_zs, gt_b, last_z_b, last_raw_b, metrics_b_zs,
                       past_raw=past_raw_b, transcriptions=transcripts_b)
        )

        # PATH B StepPredictor (optional)
        try:
            step_pred = load_step_predictor(cfg, device)
            print("\n=== PATH B StepPredictor: fine-tuned head ===")
            pred_b_sp = _apply_head(cm_reps, step_pred, device)
            metrics_b_sp = compute_metrics(pred_b_sp, gt_b)
            print(f"  Overall MSE : {metrics_b_sp['overall_mse']:.5f}")
            (cfg.RESULTS_DIR / "path_b_metrics.json").write_text(
                json.dumps(metrics_b_sp, indent=2)
            )
            all_paths.append(
                PathResult("B: StepPredictor", "coral", pred_b_sp, gt_b, last_z_b, last_raw_b, metrics_b_sp,
                           past_raw=past_raw_b, transcriptions=transcripts_b)
            )
        except FileNotFoundError as e:
            print(f"\n  [SKIP StepPredictor] {e}")

    except FileNotFoundError as e:
        print(f"\n  [SKIP cross-modal] {e}")
        print("  Run contrastive + bijective training first.")

    # ---- Generate all plots -------------------------------------------------
    print(f"\n=== Generating {15} plots in {plots_dir} ===")
    saved = make_all_eval_plots(
        paths        = all_paths,
        feature_mean = feature_mean,
        feature_std  = feature_std,
        out_dir      = plots_dir,
        n_samples    = cfg.N_VIZ_SAMPLES,
    )
    print(f"\nSaved {len(saved)} files to {plots_dir}")

    # ---- Print console summary ----------------------------------------------
    print("\n" + "=" * 65)
    print(f"{'Path':<25}  {'N':>7}  {'Overall MSE':>12}  {'t+1':>7}  {'t+4':>7}")
    print("-" * 65)
    for p in all_paths:
        m = p.metrics
        print(
            f"{p.label:<25}  {p.n_samples:>7,}  {m['overall_mse']:>12.5f}"
            f"  {m['per_step_mse'][0]:>7.4f}  {m['per_step_mse'][-1]:>7.4f}"
        )
    print("=" * 65)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    evaluate(NextStepConfig)
