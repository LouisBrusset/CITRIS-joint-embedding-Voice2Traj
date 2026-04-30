"""
pipeline.py — Trajectory → ATC voice transcription retrieval.

Given pre-computed trajectory embeddings (output of the MAE encoder, shape
(14, 128) or flattened (1792,)), this module retrieves the most likely ATC
voice transcription via a two-stage mapping followed by kNN search:

  Stage 1 — trajectory embedding space → voice embedding space
  ─────────────────────────────────────────────────────────────
  Mode USE_FFNN_PROJ=True  (encoder + projection head + inverted voice RealNVP):
    traj_emb (1792) → FFNN traj proj → joint (2048)
                    → voice_realnvp.joint_to_emb → voice_emb (1280)

  Mode USE_FFNN_PROJ=False (double RealNVP, no FFNN projectors):
    traj_emb (1792) → traj_realnvp.emb_to_joint → joint (2048)
                    → voice_realnvp.joint_to_emb → voice_emb (1280)

  Stage 2 — kNN retrieval in voice embedding space
  ─────────────────────────────────────────────────
  The predicted voice_emb is compared against the pre-built lookup table
  (training voice embeddings → transcription text) using either cosine or L2
  distance.  The k nearest neighbours' transcriptions are returned.

Typical usage
─────────────
    from joint_embedding_voice2traj.training.next_sentence_prediction.pipeline import (
        VoiceRetrievalPipeline,
    )

    pipeline = VoiceRetrievalPipeline()          # loads models + lookup table once

    # traj_emb: numpy array (14, 128) or (1792,) — output of the MAE encoder
    result = pipeline.retrieve(traj_emb)[0]
    print(result.transcriptions[0])              # best-matching sentence
    print(result.distances[0])                   # distance to that match
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

from joint_embedding_voice2traj.ml_tools.device_selection import select_torch_device
from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN
from joint_embedding_voice2traj.model.real_nvp import DirectionalRealNVP
from joint_embedding_voice2traj.training.next_sentence_prediction.config_nsp import NSPConfig


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class RetrievalResult:
    """Holds the kNN retrieval output for one query trajectory embedding."""
    transcriptions: list[str]    # retrieved ATC transcription text(s)
    distances: list[float]       # distances to the retrieved lookup entries
    sample_indices: list[int]    # sample_index of each retrieved entry
    towers: list[str]            # tower name of each retrieved entry
    voice_embedding: np.ndarray  # predicted voice embedding (VOICE_DIM,)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class VoiceRetrievalPipeline:
    """
    End-to-end pipeline: trajectory embedding → voice transcription retrieval.

    Load once, then call ``retrieve()`` repeatedly.

    Args:
        cfg:    Config class (default: NSPConfig).
        device: Torch device to run model inference on.  Auto-selected when None.
    """

    def __init__(
        self,
        cfg: type[NSPConfig] = NSPConfig,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = device or select_torch_device("cuda")
        self._load_models()
        self._load_lookup_table()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _load_models(self) -> None:
        nvp_kwargs = dict(
            n_blocks=self.cfg.N_BLOCKS,
            hidden_dims=self.cfg.HIDDEN_DIMS,
            use_actnorm=self.cfg.USE_ACTNORM,
            use_tanh=self.cfg.USE_TANH,
            scale_factor=self.cfg.SCALE_FACTOR,
            shift_factor=self.cfg.SHIFT_FACTOR,
        )

        # ── Contrastive FFNN projectors ────────────────────────────────
        self.traj_proj = FFNN(
            input_dim=self.cfg.TRAJ_DIM,
            output_dim=self.cfg.JOINT_DIM,
            hidden_dims=[self.cfg.HIDDEN_DIM],
            dropout=self.cfg.DROPOUT,
        ).to(self.device)

        self.voice_proj = FFNN(
            input_dim=self.cfg.VOICE_DIM,
            output_dim=self.cfg.JOINT_DIM,
            hidden_dims=[self.cfg.HIDDEN_DIM],
            dropout=self.cfg.DROPOUT,
        ).to(self.device)

        contrastive_ckpt = torch.load(
            self.cfg.CONTRASTIVE_CHECKPOINT,
            map_location=self.device,
            weights_only=False,
        )
        self.traj_proj.load_state_dict(contrastive_ckpt["traj_proj"])
        self.voice_proj.load_state_dict(contrastive_ckpt["voice_proj"])
        self.traj_proj.eval()
        self.voice_proj.eval()

        # ── Bijective RealNVPs ─────────────────────────────────────────
        self.voice_realnvp = DirectionalRealNVP(
            joint_dim=self.cfg.JOINT_DIM,
            emb_dim=self.cfg.VOICE_DIM,
            **nvp_kwargs,
        ).to(self.device)

        self.traj_realnvp = DirectionalRealNVP(
            joint_dim=self.cfg.JOINT_DIM,
            emb_dim=self.cfg.TRAJ_DIM,
            **nvp_kwargs,
        ).to(self.device)

        bijective_ckpt = torch.load(
            self.cfg.BIJECTIVE_CHECKPOINT,
            map_location=self.device,
            weights_only=False,
        )
        self.voice_realnvp.load_state_dict(bijective_ckpt["voice_realnvp"])
        self.traj_realnvp.load_state_dict(bijective_ckpt["traj_realnvp"])

        # ActNorm1D.initialized is a plain Python bool — not saved in state_dict.
        # After load_state_dict it resets to False, causing the first forward pass
        # to overwrite trained log_scale/bias with input statistics.  Force it True.
        for model in (self.voice_realnvp, self.traj_realnvp):
            for module in model.modules():
                if hasattr(module, "initialized") and isinstance(module.initialized, bool):
                    object.__setattr__(module, "initialized", True)

        self.voice_realnvp.eval()
        self.traj_realnvp.eval()

        print(
            f"[NSP pipeline] Models loaded  "
            f"(mode={'FFNN+RealNVP' if self.cfg.USE_FFNN_PROJ else 'double RealNVP'})\n"
            f"  contrastive : {self.cfg.CONTRASTIVE_CHECKPOINT}\n"
            f"  bijective   : {self.cfg.BIJECTIVE_CHECKPOINT}"
        )

    def _load_lookup_table(self) -> None:
        if not self.cfg.LOOKUP_TABLE_PATH.exists():
            raise FileNotFoundError(
                f"Lookup table not found: {self.cfg.LOOKUP_TABLE_PATH}\n"
                "Run build_lookup_table.py first."
            )
        data = np.load(self.cfg.LOOKUP_TABLE_PATH, allow_pickle=True)

        self._lut_emb: np.ndarray = data["embeddings"].astype(np.float32)  # (N, VOICE_DIM)
        self._lut_trans: np.ndarray = data["transcriptions"]                # (N,) object
        self._lut_sidx: np.ndarray = data["sample_indices"]                 # (N,) int32
        self._lut_towers: np.ndarray = data["towers"]                       # (N,) object

        # Pre-normalise embeddings for cosine similarity (computed once)
        norms = np.linalg.norm(self._lut_emb, axis=1, keepdims=True)
        self._lut_emb_norm: np.ndarray = self._lut_emb / (norms + 1e-12)

        print(
            f"[NSP pipeline] Lookup table: {len(self._lut_emb):,} entries  "
            f"→ {self.cfg.LOOKUP_TABLE_PATH}"
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _traj_to_voice_emb(self, traj_emb: torch.Tensor) -> torch.Tensor:
        """
        Map trajectory embeddings (B, TRAJ_DIM) → voice embeddings (B, VOICE_DIM).

        Mode controlled by cfg.USE_FFNN_PROJ:
          True  — FFNN traj proj  → joint → voice_realnvp.joint_to_emb
          False — traj_realnvp.emb_to_joint → joint → voice_realnvp.joint_to_emb
        """
        if self.cfg.USE_FFNN_PROJ:
            joint = self.traj_proj(traj_emb)                      # (B, JOINT_DIM)
        else:
            joint = self.traj_realnvp.emb_to_joint(traj_emb)     # (B, JOINT_DIM)

        return self.voice_realnvp.joint_to_emb(joint)             # (B, VOICE_DIM)

    def _knn_search(
        self,
        queries: np.ndarray,                              # (B, VOICE_DIM)
        k: int,
        metric: Literal["cosine", "l2"],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (indices, distances) each of shape (B, k).

        cosine: distance = 1 − cosine_similarity  ∈ [0, 2]
        l2:     Euclidean distance
        """
        B = len(queries)

        if metric == "cosine":
            q_norm = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12)
            # (B, N) similarity matrix
            sims = q_norm @ self._lut_emb_norm.T
            # highest similarity = smallest cosine distance
            top_idx = np.argsort(-sims, axis=1)[:, :k]             # (B, k)
            dists = 1.0 - sims[np.arange(B)[:, None], top_idx]     # (B, k)

        else:  # l2  — computed in chunks to avoid large memory allocation
            N = len(self._lut_emb)
            all_dists = np.empty((B, N), dtype=np.float32)
            chunk = 4096
            for start in range(0, N, chunk):
                end = min(start + chunk, N)
                diff = queries[:, None, :] - self._lut_emb[None, start:end, :]  # (B, c, D)
                all_dists[:, start:end] = np.linalg.norm(diff, axis=2)
            top_idx = np.argsort(all_dists, axis=1)[:, :k]         # (B, k)
            dists = all_dists[np.arange(B)[:, None], top_idx]      # (B, k)

        return top_idx, dists

    def retrieve(
        self,
        traj_emb: np.ndarray | torch.Tensor,
        top_k: int | None = None,
        metric: Literal["cosine", "l2"] | None = None,
    ) -> list[RetrievalResult]:
        """
        Retrieve the most likely ATC transcription(s) for trajectory embedding(s).

        Args:
            traj_emb: MAE encoder output for one or several trajectories.
                      Accepted shapes:
                        (TRAJ_DIM,)                    single sample, already flat
                        (TRAJ_SEQ_LEN, TRAJ_D_MODEL)   single sample, 2-D
                        (B, TRAJ_DIM)                  batch, already flat
                        (B, TRAJ_SEQ_LEN, TRAJ_D_MODEL) batch, 3-D
            top_k:   Number of nearest neighbours.  Defaults to cfg.TOP_K.
            metric:  "cosine" or "l2".  Defaults to cfg.DISTANCE_METRIC.

        Returns:
            List of RetrievalResult — one per query sample (length = B).
        """
        if top_k is None:
            top_k = self.cfg.TOP_K
        if metric is None:
            metric = self.cfg.DISTANCE_METRIC  # type: ignore[assignment]

        # ── Normalise input to (B, TRAJ_DIM) tensor ───────────────────
        if isinstance(traj_emb, np.ndarray):
            traj_t = torch.from_numpy(traj_emb.astype(np.float32))
        else:
            traj_t = traj_emb.float()

        if traj_t.ndim == 1:
            # (TRAJ_DIM,) → (1, TRAJ_DIM)
            traj_t = traj_t.unsqueeze(0)
        elif traj_t.ndim == 2 and traj_t.shape != (1, self.cfg.TRAJ_DIM):
            # (TRAJ_SEQ_LEN, TRAJ_D_MODEL) → (1, TRAJ_DIM)
            traj_t = traj_t.reshape(1, -1)
        elif traj_t.ndim == 3:
            # (B, TRAJ_SEQ_LEN, TRAJ_D_MODEL) → (B, TRAJ_DIM)
            B = traj_t.shape[0]
            traj_t = traj_t.reshape(B, -1)

        traj_t = traj_t.to(self.device)

        # ── Stage 1 — map to voice embedding space ─────────────────────
        voice_emb = self._traj_to_voice_emb(traj_t)    # (B, VOICE_DIM)
        voice_np = voice_emb.cpu().numpy()

        # ── Stage 2 — kNN in voice space ───────────────────────────────
        top_idx, dists = self._knn_search(voice_np, k=top_k, metric=metric)

        # ── Build results ───────────────────────────────────────────────
        results: list[RetrievalResult] = []
        for b in range(len(voice_np)):
            idx = top_idx[b]  # (k,)
            results.append(
                RetrievalResult(
                    transcriptions=[str(self._lut_trans[i]) for i in idx],
                    distances=dists[b].tolist(),
                    sample_indices=[int(self._lut_sidx[i]) for i in idx],
                    towers=[str(self._lut_towers[i]) for i in idx],
                    voice_embedding=voice_np[b],
                )
            )

        return results


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def retrieve_sentence(
    traj_emb: np.ndarray | torch.Tensor,
    cfg: type[NSPConfig] = NSPConfig,
    device: torch.device | None = None,
    top_k: int | None = None,
    metric: Literal["cosine", "l2"] | None = None,
) -> list[RetrievalResult]:
    """
    Stateless convenience wrapper — builds the pipeline on each call.

    Prefer instantiating ``VoiceRetrievalPipeline`` directly when making
    multiple inference calls (avoids reloading models and the lookup table).
    """
    pipeline = VoiceRetrievalPipeline(cfg=cfg, device=device)
    return pipeline.retrieve(traj_emb, top_k=top_k, metric=metric)
