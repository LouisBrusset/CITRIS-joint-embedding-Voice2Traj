"""
plots.py — Comprehensive visualisation suite for next-step trajectory prediction.

All functions accept a list of PathResult objects so the same set of plots
is generated for any number of evaluated paths (Path A, Path B, etc.).

Exports
-------
    PathResult           — lightweight dataclass grouping prediction arrays + metadata
    make_all_eval_plots  — call everything; returns list of saved file paths
    make_training_plots  — loss / lr / per-step plots from the training history
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from scipy import stats as scipy_stats


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class PathResult:
    label:          str
    color:          str
    pred_deltas:    np.ndarray          # (N, N_FUTURE, N_FEATURES)  delta z-scores
    gt_deltas:      np.ndarray          # (N, N_FUTURE, N_FEATURES)
    last_z:         np.ndarray          # (N, N_FEATURES)  z-score at step N_CONTEXT-1
    last_raw:       np.ndarray          # (N, N_FEATURES)  raw feature at step N_CONTEXT-1
    metrics:        dict                = field(default_factory=dict)
    past_raw:       np.ndarray | None   = None  # (N, N_CONTEXT, N_FEATURES) optional
    transcriptions: np.ndarray | None   = None  # (N,) array of str

    @property
    def n_samples(self) -> int:
        return len(self.pred_deltas)

    @property
    def per_sample_mse(self) -> np.ndarray:
        """MSE averaged over steps and features, one value per sample. (N,)"""
        return ((self.pred_deltas - self.gt_deltas) ** 2).mean(axis=(1, 2))

    @property
    def errors(self) -> np.ndarray:
        """Signed errors (pred - gt). (N, N_FUTURE, N_FEATURES)"""
        return self.pred_deltas - self.gt_deltas


FEATURE_NAMES = ["lon", "lat", "alt", "vel", "track", "vrate"]
FEATURE_UNITS = ["°",   "°",  "ft",  "kt",  "°",     "ft/min"]
STEP_LABELS   = ["t+1", "t+2", "t+3", "t+4"]
PATH_LINESTYLES = ["-", "--", "-."]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _select_indices(
    paths:   Sequence[PathResult],
    n:       int,
    mode:    str = "best",   # "best" | "worst" | "random"
    rng:     np.random.Generator | None = None,
) -> list[int]:
    """
    Return n sample indices from the common range of all paths.

    mode="best"   — lowest per-sample MAE (averaged across paths)
    mode="worst"  — highest per-sample MAE
    mode="random" — uniform random

    MAE is used instead of MSE to avoid bias toward samples with near-zero
    absolute values, where MSE would be artificially small regardless of the
    relative prediction quality.
    """
    max_valid = min(p.n_samples for p in paths)
    if mode == "random":
        if rng is None:
            rng = np.random.default_rng(42)
        return rng.choice(max_valid, size=min(n, max_valid), replace=False).tolist()

    # Average per-sample MAE across all paths
    avg_mae = np.zeros(max_valid, dtype=np.float64)
    for p in paths:
        avg_mae += np.abs(p.pred_deltas[:max_valid] - p.gt_deltas[:max_valid]).mean(axis=(1, 2))
    avg_mae /= len(paths)

    sorted_idx = np.argsort(avg_mae)   # ascending = best first
    if mode == "worst":
        sorted_idx = sorted_idx[::-1]
    return sorted_idx[:min(n, max_valid)].tolist()


def _reconstruct_raw(
    deltas:       np.ndarray,   # (N, H, F)
    last_z:       np.ndarray,   # (N, F)
    feature_mean: np.ndarray,   # (F,)
    feature_std:  np.ndarray,   # (F,)
) -> np.ndarray:                # (N, H, F)
    N, H, F = deltas.shape
    z = np.empty((N, H, F), dtype=np.float32)
    prev = last_z.copy()
    for t in range(H):
        z[:, t, :] = prev + deltas[:, t, :]
        prev = z[:, t, :]
    return z * feature_std + feature_mean


def _figsize(w: float, h: float):
    return (w, h)


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


# ===========================================================================
# 1. MSE BAR CHART — per future step
# ===========================================================================

def plot_step_mse_bar(paths: Sequence[PathResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=_figsize(7, 4))
    n = len(paths)
    x = np.arange(len(STEP_LABELS))
    w = 0.8 / n
    for i, p in enumerate(paths):
        vals = np.array(p.metrics["per_step_mse"])
        ax.bar(x + (i - (n - 1) / 2) * w, vals, w,
               label=p.label, color=p.color, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(STEP_LABELS)
    ax.set_ylabel("MSE (delta z-score)")
    ax.set_title("Prediction error per future step")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    return _save(fig, out)


# ===========================================================================
# 2. MSE BAR CHART — per feature
# ===========================================================================

def plot_feature_mse_bar(paths: Sequence[PathResult], out: Path) -> Path:
    F = paths[0].pred_deltas.shape[2]
    labels = FEATURE_NAMES[:F]
    fig, ax = plt.subplots(figsize=_figsize(9, 4))
    n = len(paths)
    x = np.arange(F)
    w = 0.8 / n
    for i, p in enumerate(paths):
        vals = np.array(p.metrics["per_feature_mse"])
        ax.bar(x + (i - (n - 1) / 2) * w, vals, w,
               label=p.label, color=p.color, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("MSE (delta z-score)")
    ax.set_title("Prediction error per feature (avg over 4 future steps)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    return _save(fig, out)


# ===========================================================================
# 3. MSE HEATMAP — step × feature for each path
# ===========================================================================

def plot_mse_heatmaps(paths: Sequence[PathResult], out: Path) -> Path:
    H = paths[0].pred_deltas.shape[1]
    F = paths[0].pred_deltas.shape[2]
    n = len(paths)
    fig, axes = plt.subplots(1, n, figsize=_figsize(5 * n, 4))
    if n == 1:
        axes = [axes]

    # Global color scale
    all_mse = []
    for p in paths:
        sq = (p.pred_deltas - p.gt_deltas) ** 2
        all_mse.append(sq.mean(axis=0))   # (H, F)
    vmin = min(m.min() for m in all_mse)
    vmax = max(m.max() for m in all_mse)

    for ax, p, mse in zip(axes, paths, all_mse):
        im = ax.imshow(mse, aspect="auto", cmap="YlOrRd",
                       vmin=vmin, vmax=vmax)
        ax.set_xticks(range(F))
        ax.set_xticklabels(FEATURE_NAMES[:F], rotation=40, ha="right", fontsize=9)
        ax.set_yticks(range(H))
        ax.set_yticklabels(STEP_LABELS[:H])
        ax.set_title(p.label, fontsize=11)
        for i in range(H):
            for j in range(F):
                ax.text(j, i, f"{mse[i, j]:.3f}", ha="center", va="center",
                        fontsize=8, color="black" if mse[i, j] < vmax * 0.7 else "white")
        plt.colorbar(im, ax=ax, shrink=0.8, label="MSE")

    fig.suptitle("MSE heatmap: future step × feature", fontsize=13, y=1.02)
    return _save(fig, out)


# ===========================================================================
# 4. ERROR BOXPLOT — per-sample MSE distribution
# ===========================================================================

def plot_error_boxplots(paths: Sequence[PathResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=_figsize(6, 4))
    data   = [p.per_sample_mse for p in paths]
    labels = [p.label for p in paths]
    colors = [p.color for p in paths]
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False,
                    showfliers=True, flierprops={"marker": ".", "markersize": 3, "alpha": 0.3})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel("Per-sample MSE (delta z-score)")
    ax.set_title("Distribution of prediction error per sample")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_yscale("log")
    return _save(fig, out)


# ===========================================================================
# 5. ERROR CDF — cumulative distribution of per-sample MSE
# ===========================================================================

def plot_error_cdf(paths: Sequence[PathResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=_figsize(7, 4))
    for p in paths:
        mse_sorted = np.sort(p.per_sample_mse)
        cdf = np.arange(1, len(mse_sorted) + 1) / len(mse_sorted)
        ax.plot(mse_sorted, cdf, color=p.color, label=p.label, linewidth=2)
    ax.set_xlabel("Per-sample MSE (delta z-score)")
    ax.set_ylabel("Cumulative fraction of samples")
    ax.set_title("CDF of prediction error")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale("log")
    return _save(fig, out)


# ===========================================================================
# 6. VIOLIN PLOT — error distribution per future step
# ===========================================================================

def plot_error_violin(paths: Sequence[PathResult], out: Path) -> Path:
    H = paths[0].pred_deltas.shape[1]
    n = len(paths)
    fig, axes = plt.subplots(1, H, figsize=_figsize(4 * H, 5), sharey=True)
    if H == 1:
        axes = [axes]

    for t, ax in enumerate(axes):
        data   = [p.per_sample_mse for p in paths]   # rough: use step-specific below
        step_data = [((p.pred_deltas - p.gt_deltas)[:, t, :] ** 2).mean(axis=1)
                     for p in paths]
        parts = ax.violinplot(step_data, positions=range(n), showmedians=True, showextrema=True)
        for j, (pc, p) in enumerate(zip(parts["bodies"], paths)):
            pc.set_facecolor(p.color)
            pc.set_alpha(0.6)
        ax.set_xticks(range(n))
        ax.set_xticklabels([p.label for p in paths], rotation=20, ha="right", fontsize=8)
        ax.set_title(STEP_LABELS[t])
        ax.grid(True, axis="y", alpha=0.3)
        if t == 0:
            ax.set_ylabel("MSE (delta z-score)")

    fig.suptitle("Error distribution per future step (violin)", fontsize=13)
    return _save(fig, out)


# ===========================================================================
# 7. SCATTER — predicted vs actual delta z-scores (per feature)
# ===========================================================================

def plot_scatter_pred_vs_actual(
    paths: Sequence[PathResult],
    out:   Path,
    max_pts: int = 2000,
) -> Path:
    F = paths[0].pred_deltas.shape[2]
    n = len(paths)
    fig, axes = plt.subplots(n, F, figsize=_figsize(3.5 * F, 3.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    if F == 1:
        axes = axes[:, np.newaxis]

    for row, p in enumerate(paths):
        pred_flat = p.pred_deltas.reshape(-1, F)   # (N*H, F)
        gt_flat   = p.gt_deltas.reshape(-1, F)
        idx = np.random.choice(len(pred_flat), min(max_pts, len(pred_flat)), replace=False)
        for col in range(F):
            ax = axes[row, col]
            gt_s   = gt_flat[idx, col]
            pred_s = pred_flat[idx, col]
            ax.scatter(gt_s, pred_s, s=4, alpha=0.3, color=p.color)
            lim = max(abs(gt_s).max(), abs(pred_s).max()) * 1.05
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=0.8, alpha=0.5)
            r2 = np.corrcoef(gt_s, pred_s)[0, 1] ** 2
            ax.set_title(f"{FEATURE_NAMES[col]}  R²={r2:.3f}", fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{p.label}\npredicted", fontsize=8)
            if row == n - 1:
                ax.set_xlabel("actual", fontsize=8)
            ax.tick_params(labelsize=7)

    fig.suptitle("Predicted vs actual delta z-scores (all future steps pooled)", fontsize=12)
    return _save(fig, out)


# ===========================================================================
# 8. R² BAR CHART — per feature, per path
# ===========================================================================

def plot_r2_bar(paths: Sequence[PathResult], out: Path) -> Path:
    F = paths[0].pred_deltas.shape[2]
    labels = FEATURE_NAMES[:F]
    r2_all = []
    for p in paths:
        pred_flat = p.pred_deltas.reshape(-1, F)
        gt_flat   = p.gt_deltas.reshape(-1, F)
        r2 = []
        for f in range(F):
            corr = np.corrcoef(gt_flat[:, f], pred_flat[:, f])[0, 1]
            r2.append(corr ** 2 if np.isfinite(corr) else 0.0)
        r2_all.append(r2)

    n = len(paths)
    x = np.arange(F)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=_figsize(9, 4))
    for i, (p, r2) in enumerate(zip(paths, r2_all)):
        ax.bar(x + (i - (n - 1) / 2) * w, r2, w,
               label=p.label, color=p.color, alpha=0.85)
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("R² (prediction vs actual)")
    ax.set_title("Coefficient of determination per feature")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    return _save(fig, out)


# ===========================================================================
# 9. ERROR HISTOGRAM — signed prediction error per feature
# ===========================================================================

def plot_error_histograms(paths: Sequence[PathResult], out: Path) -> Path:
    F = paths[0].pred_deltas.shape[2]
    fig, axes = plt.subplots(2, 3, figsize=_figsize(13, 7))
    axes_flat = axes.flatten()

    for f in range(F):
        ax = axes_flat[f]
        for p in paths:
            errs = p.errors[:, :, f].flatten()   # signed errors pooled over steps
            ax.hist(errs, bins=60, density=True, alpha=0.45,
                    color=p.color, label=p.label)
            # Overlay Gaussian fit
            mu, sigma = errs.mean(), errs.std()
            xs = np.linspace(errs.min(), errs.max(), 200)
            ax.plot(xs, scipy_stats.norm.pdf(xs, mu, sigma),
                    color=p.color, linewidth=1.5)
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(f"{FEATURE_NAMES[f]}", fontsize=11)
        ax.set_xlabel("pred – actual (delta z-score)")
        ax.set_ylabel("density")
        ax.grid(True, alpha=0.2)
        if f == 0:
            ax.legend(fontsize=8)

    fig.suptitle("Signed error distribution per feature (all future steps)", fontsize=13)
    return _save(fig, out)


# ===========================================================================
# 10. AVERAGE TRAJECTORY PROFILE — mean pred vs mean GT in RAW units
# ===========================================================================

def plot_average_trajectory(
    paths:        Sequence[PathResult],
    feature_mean: np.ndarray,
    feature_std:  np.ndarray,
    out:          Path,
) -> Path:
    F = paths[0].pred_deltas.shape[2]
    H = paths[0].pred_deltas.shape[1]
    fig, axes = plt.subplots(2, 3, figsize=_figsize(14, 8))
    axes_flat = axes.flatten()
    steps = np.arange(1, H + 1)

    for f in range(F):
        ax = axes_flat[f]
        # Ground truth (same for all paths — use first)
        gt_raw = _reconstruct_raw(
            paths[0].gt_deltas, paths[0].last_z, feature_mean, feature_std
        )  # (N, H, F)
        mean_gt = gt_raw[:, :, f].mean(axis=0)   # (H,)
        std_gt  = gt_raw[:, :, f].std(axis=0)
        ax.fill_between(steps, mean_gt - std_gt, mean_gt + std_gt,
                        alpha=0.15, color="gray")
        ax.plot(steps, mean_gt, "k--", linewidth=2, label="ground truth", zorder=5)

        for p in paths:
            pred_raw = _reconstruct_raw(p.pred_deltas, p.last_z, feature_mean, feature_std)
            mean_pred = pred_raw[:, :, f].mean(axis=0)
            std_pred  = pred_raw[:, :, f].std(axis=0)
            ax.fill_between(steps, mean_pred - std_pred, mean_pred + std_pred,
                            alpha=0.12, color=p.color)
            ax.plot(steps, mean_pred, color=p.color, linewidth=2, label=p.label)

        ax.set_title(f"{FEATURE_NAMES[f]} [{FEATURE_UNITS[f]}]", fontsize=11)
        ax.set_xlabel("future step")
        ax.set_xticks(steps)
        ax.set_xticklabels(STEP_LABELS[:H])
        ax.grid(True, alpha=0.3)
        if f == 0:
            ax.legend(fontsize=8)

    fig.suptitle("Average predicted vs actual trajectory (raw units, ±1σ)", fontsize=13)
    return _save(fig, out)


# ===========================================================================
# 11. CUMULATIVE RAW ERROR — mean |error| in physical units per step
# ===========================================================================

def plot_cumulative_raw_error(
    paths:        Sequence[PathResult],
    feature_mean: np.ndarray,
    feature_std:  np.ndarray,
    out:          Path,
) -> Path:
    F = paths[0].pred_deltas.shape[2]
    H = paths[0].pred_deltas.shape[1]
    fig, axes = plt.subplots(2, 3, figsize=_figsize(14, 7))
    axes_flat = axes.flatten()
    steps = np.arange(1, H + 1)

    for f in range(F):
        ax = axes_flat[f]
        for p, ls in zip(paths, PATH_LINESTYLES):
            pred_raw = _reconstruct_raw(p.pred_deltas, p.last_z, feature_mean, feature_std)
            gt_raw   = _reconstruct_raw(p.gt_deltas,   p.last_z, feature_mean, feature_std)
            mae_per_step = np.abs(pred_raw[:, :, f] - gt_raw[:, :, f]).mean(axis=0)
            ax.plot(steps, mae_per_step, marker="o", linestyle=ls,
                    color=p.color, linewidth=2, label=p.label)
        ax.set_title(f"{FEATURE_NAMES[f]} [{FEATURE_UNITS[f]}]", fontsize=11)
        ax.set_xlabel("future step")
        ax.set_ylabel("mean |error|")
        ax.set_xticks(steps)
        ax.set_xticklabels(STEP_LABELS[:H])
        ax.grid(True, alpha=0.3)
        if f == 0:
            ax.legend(fontsize=8)

    fig.suptitle("Mean absolute error per future step in physical units", fontsize=13)
    return _save(fig, out)


# ===========================================================================
# 12. LAT/LON ENDPOINT SCATTER — last predicted vs actual position (t+4)
# ===========================================================================

def plot_latlon_scatter(
    paths:        Sequence[PathResult],
    feature_mean: np.ndarray,
    feature_std:  np.ndarray,
    out:          Path,
    max_pts:      int = 1500,
) -> Path:
    lon_idx, lat_idx = 0, 1
    n = len(paths)
    fig, axes = plt.subplots(1, n, figsize=_figsize(5 * n, 5), squeeze=False)

    for col, p in enumerate(paths):
        ax = axes[0, col]
        idx = np.random.choice(p.n_samples, min(max_pts, p.n_samples), replace=False)
        gt_raw   = _reconstruct_raw(p.gt_deltas[idx],   p.last_z[idx], feature_mean, feature_std)
        pred_raw = _reconstruct_raw(p.pred_deltas[idx], p.last_z[idx], feature_mean, feature_std)

        # Last predicted step (t+4)
        gt_lon,   gt_lat   = gt_raw[:, -1, lon_idx],   gt_raw[:, -1, lat_idx]
        pred_lon, pred_lat = pred_raw[:, -1, lon_idx], pred_raw[:, -1, lat_idx]

        ax.scatter(gt_lon,   gt_lat,   s=10, color="steelblue", alpha=0.4, label="ground truth (t+4)")
        ax.scatter(pred_lon, pred_lat, s=10, color=p.color,     alpha=0.4, label=f"predicted (t+4)")

        # Displacement arrows for a subsample
        n_arrows = min(150, len(idx))
        rng = np.random.default_rng(0)
        arr_idx = rng.choice(len(idx), n_arrows, replace=False)
        for j in arr_idx:
            ax.annotate(
                "", xy=(pred_lon[j], pred_lat[j]),
                xytext=(gt_lon[j], gt_lat[j]),
                arrowprops=dict(arrowstyle="->", color="gray", lw=0.5, alpha=0.4),
            )

        ax.set_xlabel("longitude [°]")
        ax.set_ylabel("latitude [°]")
        ax.set_title(p.label)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Endpoint position (t+4): ground truth vs predicted in lat/lon", fontsize=13)
    return _save(fig, out)


# ===========================================================================
# 13. SAMPLE TRAJECTORIES — lat / lon / alt line plots
# ===========================================================================

def plot_sample_trajectories(
    paths:        Sequence[PathResult],
    feature_mean: np.ndarray,
    feature_std:  np.ndarray,
    n_samples:    int,
    out:          Path,
) -> Path:
    n = min(n_samples, paths[0].n_samples)
    feat_order = [("lat [°]", 1), ("lon [°]", 0), ("alt [ft]", 2)]
    n_rows = 3 * len(paths)
    fig, axes = plt.subplots(n_rows, n, figsize=_figsize(4 * n, 3.5 * n_rows))
    if n == 1:
        axes = axes[:, np.newaxis]

    for p_idx, p in enumerate(paths):
        gt_raw   = _reconstruct_raw(p.gt_deltas[:n],   p.last_z[:n], feature_mean, feature_std)
        pred_raw = _reconstruct_raw(p.pred_deltas[:n], p.last_z[:n], feature_mean, feature_std)
        base_row = p_idx * 3
        for col in range(n):
            anchor = p.last_raw[col]
            for row_off, (fname, fi) in enumerate(feat_order):
                ax = axes[base_row + row_off, col]
                gt_v   = np.concatenate([[anchor[fi]], gt_raw[col, :, fi]])
                pred_v = np.concatenate([[anchor[fi]], pred_raw[col, :, fi]])
                steps  = np.arange(5)
                ax.plot(steps, gt_v,   "o-",  color="steelblue", label="GT",   linewidth=2)
                ax.plot(steps, pred_v, "s--", color=p.color,     label="pred", linewidth=1.8)
                ax.axvline(0, color="gray", linestyle=":", linewidth=0.8)
                ax.set_xticks(steps)
                ax.set_xticklabels(["t0"] + STEP_LABELS)
                if row_off == 0:
                    ax.set_title(f"[{p.label}] sample {col + 1}", fontsize=9)
                if col == 0:
                    ax.set_ylabel(fname, fontsize=9)
                if col == 0 and row_off == 0:
                    ax.legend(fontsize=7)
                ax.grid(True, alpha=0.3)

    fig.suptitle("Predicted vs ground-truth (raw physical units)", fontsize=13)
    return _save(fig, out)


# ===========================================================================
# 14. FULL SEQUENCE PLOT — past (10 steps) + GT future + predicted future
#     One random sample, all 6 features, all paths overlaid
# ===========================================================================

def plot_full_sequence(
    paths:        Sequence[PathResult],
    feature_mean: np.ndarray,
    feature_std:  np.ndarray,
    out:          Path,
    n_samples:    int = 10,
    mode:         str = "best",   # "best" | "worst" | "random"
    rng:          np.random.Generator | None = None,
) -> Path:
    """
    Plot the full 14-step sequence for n_samples random samples.

    Layout : features as rows (6), samples as columns (n_samples).
    Each cell shows: 10 past steps (grey) + GT future (blue) + each path's
    prediction (coloured dashed lines).

    Requires PathResult.past_raw (N, N_CONTEXT, N_FEATURES). Falls back to
    the anchor point at step 9 if not available.
    """
    has_past = [p for p in paths if p.past_raw is not None]
    ref      = has_past[0] if has_past else paths[0]

    indices  = _select_indices(paths, n_samples, mode=mode, rng=rng)
    n_actual = len(indices)

    F = paths[0].pred_deltas.shape[2]
    H = paths[0].pred_deltas.shape[1]

    past_steps   = np.arange(10)
    future_steps = np.arange(9, 10 + H)   # includes anchor at step 9

    fig, axes = plt.subplots(
        F, n_actual,
        figsize=_figsize(3.2 * n_actual, 3.0 * F),
        squeeze=False,
    )

    # Per-sample MAE for each path (used for subtitle)
    max_valid = min(p.n_samples for p in paths)
    avg_mae_all = np.zeros(max_valid)
    for p in paths:
        avg_mae_all += np.abs(p.pred_deltas[:max_valid] - p.gt_deltas[:max_valid]).mean(axis=(1, 2))
    avg_mae_all /= len(paths)

    for col, s_idx in enumerate(indices):
        # Reconstruct raw futures for each path
        futures_raw: dict[str, np.ndarray] = {}
        for p in paths:
            futures_raw[p.label] = _reconstruct_raw(
                p.pred_deltas[[s_idx]], p.last_z[[s_idx]], feature_mean, feature_std
            )[0]   # (H, F)

        gt_raw = _reconstruct_raw(
            paths[0].gt_deltas[[s_idx]], paths[0].last_z[[s_idx]], feature_mean, feature_std
        )[0]   # (H, F)

        for row in range(F):
            ax = axes[row, col]

            # Past context
            if ref.past_raw is not None:
                past_vals = ref.past_raw[s_idx, :, row]
            else:
                past_vals = np.full(10, paths[0].last_raw[s_idx, row])

            ax.plot(past_steps, past_vals,
                    color="dimgray", linewidth=1.8, marker="o", markersize=3,
                    label="context" if col == 0 else "_", zorder=5)
            ax.axvspan(-0.5, 9.5, alpha=0.06, color="gray")
            ax.axvline(9, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

            # Ground truth future
            anchor = past_vals[-1]
            ax.plot(future_steps, np.concatenate([[anchor], gt_raw[:, row]]),
                    color="steelblue", linewidth=2, marker="o", markersize=4,
                    linestyle="-",
                    label="ground truth" if col == 0 else "_", zorder=6)

            # Predictions
            for p, ls in zip(paths, PATH_LINESTYLES):
                ax.plot(future_steps, np.concatenate([[anchor], futures_raw[p.label][:, row]]),
                        color=p.color, linewidth=1.8, marker="s", markersize=4,
                        linestyle=ls,
                        label=p.label if col == 0 else "_", zorder=7, alpha=0.9)

            # Labels
            if row == 0:
                ax.set_title(f"#{s_idx}  MAE={avg_mae_all[s_idx]:.4f}", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{FEATURE_NAMES[row]}\n[{FEATURE_UNITS[row]}]", fontsize=8)
            ax.set_xticks(list(range(0, 10, 2)) + list(range(10, 10 + H)))
            ax.set_xticklabels(
                [str(i) for i in range(0, 10, 2)] + STEP_LABELS[:H],
                fontsize=6,
            )
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.25)

    # Single shared legend on the left-most column, top row
    axes[0, 0].legend(fontsize=7, loc="upper left")

    mode_label = {"best": "best (lowest MAE)", "worst": "worst (highest MAE)", "random": "random"}
    fig.suptitle(
        f"Full sequence — {n_actual} {mode_label.get(mode, mode)} samples  "
        "(grey=context | blue=GT | dashed=predictions)",
        fontsize=13, y=1.01,
    )
    return _save(fig, out)


# ===========================================================================
# 15. 3D TRAJECTORY PLOT — lon / lat / alt for n random samples
# ===========================================================================

def plot_3d_trajectories(
    paths:        Sequence[PathResult],
    feature_mean: np.ndarray,
    feature_std:  np.ndarray,
    out:          Path,
    n_samples:    int = 6,
    mode:         str = "best",   # "best" | "worst" | "random"
    rng:          np.random.Generator | None = None,
    elev:         float = 25.0,
    azim:         float = -60.0,
) -> Path:
    """
    3D trajectory plots (lon × lat × alt) for n random samples.

    Layout : ceil(n/3) rows × min(n,3) cols of 3D subplots.
    Each subplot shows:
      · Grey line + dots       — past context (10 steps)
      · Steelblue solid line   — ground-truth future (4 steps)
      · Coloured dashed lines  — each path's prediction
      · Floor projection       — 2-D lat/lon shadow on a fixed altitude plane
      · Vertical dashed drops  — altitude guide lines for GT future points
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)

    has_past = [p for p in paths if p.past_raw is not None]
    ref      = has_past[0] if has_past else paths[0]

    indices  = _select_indices(paths, n_samples, mode=mode, rng=rng)
    n_actual = len(indices)

    # Per-sample average MAE across all paths (for subplot titles)
    max_valid = min(p.n_samples for p in paths)
    avg_mae_all = np.zeros(max_valid)
    for p in paths:
        avg_mae_all += np.abs(p.pred_deltas[:max_valid] - p.gt_deltas[:max_valid]).mean(axis=(1, 2))
    avg_mae_all /= len(paths)

    H  = paths[0].pred_deltas.shape[1]
    # Feature indices
    LON, LAT, ALT = 0, 1, 2

    ncols = min(n_actual, 3)
    nrows = int(np.ceil(n_actual / ncols))
    fig   = plt.figure(figsize=_figsize(6.5 * ncols, 5.5 * nrows))

    for plot_i, s_idx in enumerate(indices):
        ax = fig.add_subplot(nrows, ncols, plot_i + 1, projection="3d")

        # ---- Reconstruct raw futures ----------------------------------------
        futures_raw: dict[str, np.ndarray] = {}   # label -> (H, F)
        for p in paths:
            futures_raw[p.label] = _reconstruct_raw(
                p.pred_deltas[[s_idx]], p.last_z[[s_idx]], feature_mean, feature_std
            )[0]

        gt_raw = _reconstruct_raw(
            paths[0].gt_deltas[[s_idx]], paths[0].last_z[[s_idx]], feature_mean, feature_std
        )[0]   # (H, F)

        # ---- Past context ---------------------------------------------------
        if ref.past_raw is not None:
            past_vals = ref.past_raw[s_idx]      # (10, F)
        else:
            anchor = paths[0].last_raw[s_idx]
            past_vals = np.tile(anchor, (10, 1))

        px, py, pz = past_vals[:, LON], past_vals[:, LAT], past_vals[:, ALT]

        # Anchor point (last past step) shared by all future lines
        anchor_lon = px[-1]
        anchor_lat = py[-1]
        anchor_alt = pz[-1]

        ax.plot(px, py, pz, color="dimgray", linewidth=2, marker="o",
                markersize=4, zorder=2, label="context")
        ax.scatter([px[-1]], [py[-1]], [pz[-1]],
                   color="dimgray", s=60, zorder=3)   # anchor dot

        # ---- Floor altitude for projection ----------------------------------
        z_floor = min(pz.min(), gt_raw[:, ALT].min(),
                      *(futures_raw[p.label][:, ALT].min() for p in paths)) - 200

        # Floor shadow — past
        ax.plot(px, py, z_floor, color="lightgray", linewidth=1,
                linestyle="-", alpha=0.5, zorder=1)

        # ---- Ground truth future --------------------------------------------
        gt_lon = np.concatenate([[anchor_lon], gt_raw[:, LON]])
        gt_lat = np.concatenate([[anchor_lat], gt_raw[:, LAT]])
        gt_alt = np.concatenate([[anchor_alt], gt_raw[:, ALT]])

        ax.plot(gt_lon, gt_lat, gt_alt,
                color="steelblue", linewidth=2.5, marker="o", markersize=6,
                linestyle="-", zorder=5, label="ground truth")
        # Floor shadow
        ax.plot(gt_lon, gt_lat, z_floor,
                color="steelblue", linewidth=1, linestyle="--", alpha=0.4)
        # Vertical drop lines
        for xi, yi, zi in zip(gt_lon[1:], gt_lat[1:], gt_alt[1:]):
            ax.plot([xi, xi], [yi, yi], [z_floor, zi],
                    color="steelblue", linewidth=0.7, linestyle=":", alpha=0.5)

        # ---- Predicted futures for each path --------------------------------
        for p, ls in zip(paths, PATH_LINESTYLES):
            f_raw = futures_raw[p.label]
            f_lon = np.concatenate([[anchor_lon], f_raw[:, LON]])
            f_lat = np.concatenate([[anchor_lat], f_raw[:, LAT]])
            f_alt = np.concatenate([[anchor_alt], f_raw[:, ALT]])

            ax.plot(f_lon, f_lat, f_alt,
                    color=p.color, linewidth=2, marker="s", markersize=5,
                    linestyle=ls, zorder=6, alpha=0.9, label=p.label)
            # Floor shadow
            ax.plot(f_lon, f_lat, z_floor,
                    color=p.color, linewidth=0.8, linestyle=":", alpha=0.3)

        # ---- Cosmetics ------------------------------------------------------
        ax.set_xlabel("lon [°]",  fontsize=8, labelpad=2)
        ax.set_ylabel("lat [°]",  fontsize=8, labelpad=2)
        ax.set_zlabel("alt [ft]", fontsize=8, labelpad=2)
        ax.set_title(f"#{s_idx}  MAE={avg_mae_all[s_idx]:.4f}", fontsize=9)
        ax.view_init(elev=elev, azim=azim)
        ax.tick_params(labelsize=7)

        if plot_i == 0:
            ax.legend(fontsize=7, loc="upper left")

    mode_label = {"best": "best (lowest MAE)", "worst": "worst (highest MAE)", "random": "random"}
    fig.suptitle(
        f"3-D trajectory — {n_actual} {mode_label.get(mode, mode)} samples  "
        "| grey=context · blue=GT · dashed=predictions",
        fontsize=12, y=1.01,
    )
    return _save(fig, out)


# ===========================================================================
# 16. SUMMARY TABLE — overall metrics as matplotlib table
# ===========================================================================

def plot_summary_table(paths: Sequence[PathResult], out: Path) -> Path:
    H = paths[0].pred_deltas.shape[1]
    F = paths[0].pred_deltas.shape[2]

    col_headers = (
        ["Path", "N", "Overall MSE"]
        + [f"MSE {s}" for s in STEP_LABELS[:H]]
        + [f"R² {FEATURE_NAMES[f]}" for f in range(F)]
    )
    rows = []
    for p in paths:
        pred_flat = p.pred_deltas.reshape(-1, F)
        gt_flat   = p.gt_deltas.reshape(-1, F)
        r2_vals   = []
        for f in range(F):
            corr = np.corrcoef(gt_flat[:, f], pred_flat[:, f])[0, 1]
            r2_vals.append(f"{corr**2:.3f}" if np.isfinite(corr) else "N/A")

        row = (
            [p.label, str(p.n_samples), f"{p.metrics['overall_mse']:.4f}"]
            + [f"{v:.4f}" for v in p.metrics["per_step_mse"]]
            + r2_vals
        )
        rows.append(row)

    fig, ax = plt.subplots(figsize=_figsize(max(14, len(col_headers) * 1.4), 1.2 + 0.6 * len(paths)))
    ax.axis("off")
    tbl = ax.table(
        cellText   = rows,
        colLabels  = col_headers,
        cellLoc    = "center",
        loc        = "center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.auto_set_column_width(list(range(len(col_headers))))
    # Header style
    for j in range(len(col_headers)):
        tbl[0, j].set_facecolor("#2c3e50")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    # Row alternation
    for i, p in enumerate(paths):
        c = matplotlib.colors.to_rgba(p.color, alpha=0.15)
        for j in range(len(col_headers)):
            tbl[i + 1, j].set_facecolor(c)
    fig.suptitle("Summary metrics — all paths", fontsize=13, y=0.98)
    return _save(fig, out)


# ===========================================================================
# 17. CSV SUMMARY TABLE
# ===========================================================================

def save_metrics_csv(paths: Sequence[PathResult], out: Path) -> Path:
    import csv
    H = paths[0].pred_deltas.shape[1]
    F = paths[0].pred_deltas.shape[2]
    pred_flat0 = paths[0].pred_deltas.reshape(-1, F)
    gt_flat0   = paths[0].gt_deltas.reshape(-1, F)

    fields = (
        ["path", "n_samples", "overall_mse"]
        + [f"step_mse_{s}" for s in STEP_LABELS[:H]]
        + [f"feature_mse_{FEATURE_NAMES[f]}" for f in range(F)]
        + [f"r2_{FEATURE_NAMES[f]}" for f in range(F)]
    )
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for p in paths:
            pred_flat = p.pred_deltas.reshape(-1, F)
            gt_flat   = p.gt_deltas.reshape(-1, F)
            r2_vals   = {}
            for fi in range(F):
                corr = np.corrcoef(gt_flat[:, fi], pred_flat[:, fi])[0, 1]
                r2_vals[f"r2_{FEATURE_NAMES[fi]}"] = f"{corr**2:.4f}" if np.isfinite(corr) else "nan"
            row = {
                "path":         p.label,
                "n_samples":    p.n_samples,
                "overall_mse":  f"{p.metrics['overall_mse']:.5f}",
                **{f"step_mse_{s}": f"{v:.5f}" for s, v in zip(STEP_LABELS[:H], p.metrics["per_step_mse"])},
                **{f"feature_mse_{FEATURE_NAMES[fi]}": f"{v:.5f}" for fi, v in enumerate(p.metrics["per_feature_mse"])},
                **r2_vals,
            }
            w.writerow(row)
    return out


# ===========================================================================
# 18. VOICE SHOWCASE — ATC phrase + past traj + voice-predicted future
# ===========================================================================

def plot_voice_showcase(
    path_b:       PathResult,
    feature_mean: np.ndarray,
    feature_std:  np.ndarray,
    out:          Path,
    n_samples:    int = 4,
    mode:         str = "best",
    rng:          np.random.Generator | None = None,
) -> Path:
    """
    Per-sample 2×2 panel layout:
      (row 0, col 2k)   : ATC transcription text           → subplot (1,1)
      (row 0, col 2k+1) : past lat/lon trajectory           → subplot (1,2)
      (row 1, col 2k)   : empty                             → subplot (2,1)
      (row 1, col 2k+1) : past (grey) + voice-predicted     → subplot (2,2)
    """
    import textwrap

    indices  = _select_indices([path_b], n_samples, mode=mode, rng=rng)
    n_actual = len(indices)
    LON, LAT = 0, 1

    fig, axes = plt.subplots(
        2, 2 * n_actual,
        figsize=_figsize(5.2 * n_actual, 8.0),
    )
    if n_actual == 1:
        axes = axes.reshape(2, 2)

    for col_i, s_idx in enumerate(indices):
        ax_text  = axes[0, 2 * col_i]
        ax_past  = axes[0, 2 * col_i + 1]
        ax_empty = axes[1, 2 * col_i]
        ax_pred  = axes[1, 2 * col_i + 1]

        # (1,1) — ATC transcription
        ax_text.axis("off")
        if path_b.transcriptions is not None:
            transcript = str(path_b.transcriptions[s_idx])
        else:
            transcript = f"sample #{s_idx}"
        wrapped = textwrap.fill(transcript, width=32)
        ax_text.text(
            0.5, 0.5, f'"{wrapped}"',
            ha="center", va="center", fontsize=9, style="italic",
            transform=ax_text.transAxes,
            wrap=True,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#fffde7",
                      edgecolor="#bdb76b", linewidth=1.2, alpha=0.9),
        )
        ax_text.set_title("ATC phrase", fontsize=9, pad=4)

        # (1,2) — past trajectory (lat/lon)
        if path_b.past_raw is not None:
            past = path_b.past_raw[s_idx]   # (N_CONTEXT, F)
            ax_past.plot(past[:, LON], past[:, LAT], "o-",
                         color="dimgray", linewidth=1.8, markersize=4)
            ax_past.scatter([past[-1, LON]], [past[-1, LAT]],
                            color="dimgray", s=60, zorder=5)
        ax_past.set_xlabel("lon [°]", fontsize=8)
        ax_past.set_ylabel("lat [°]", fontsize=8)
        ax_past.set_title("Past trajectory", fontsize=9, pad=4)
        ax_past.tick_params(labelsize=7)
        ax_past.ticklabel_format(useOffset=False)
        ax_past.grid(True, alpha=0.3)

        # (2,1) — empty
        ax_empty.axis("off")

        # (2,2) — past (grey) + voice-predicted future
        pred_raw = _reconstruct_raw(
            path_b.pred_deltas[[s_idx]], path_b.last_z[[s_idx]], feature_mean, feature_std
        )[0]   # (H, F)

        if path_b.past_raw is not None:
            past = path_b.past_raw[s_idx]
            anchor_lon = float(past[-1, LON])
            anchor_lat = float(past[-1, LAT])
            ax_pred.plot(past[:, LON], past[:, LAT], "o-",
                         color="dimgray", linewidth=1.8, markersize=4,
                         label="past context", zorder=4)
        else:
            anchor_lon = float(path_b.last_raw[s_idx, LON])
            anchor_lat = float(path_b.last_raw[s_idx, LAT])

        pred_lon = np.concatenate([[anchor_lon], pred_raw[:, LON]])
        pred_lat = np.concatenate([[anchor_lat], pred_raw[:, LAT]])
        ax_pred.plot(pred_lon, pred_lat, "s--",
                     color=path_b.color, linewidth=2.2, markersize=5,
                     label="voice prediction", zorder=6)
        ax_pred.scatter([anchor_lon], [anchor_lat],
                        color="black", s=50, zorder=7, marker="|")

        ax_pred.set_xlabel("lon [°]", fontsize=8)
        ax_pred.set_ylabel("lat [°]", fontsize=8)
        ax_pred.set_title("Voice → predicted trajectory", fontsize=9, pad=4)
        ax_pred.legend(fontsize=7, loc="best")
        ax_pred.tick_params(labelsize=7)
        ax_pred.ticklabel_format(useOffset=False)
        ax_pred.grid(True, alpha=0.3)

    mode_label = {"best": "best (lowest MAE)", "worst": "worst (highest MAE)", "random": "random"}
    fig.suptitle(
        f"Voice-to-Trajectory showcase  —  {n_actual} {mode_label.get(mode, mode)} samples",
        fontsize=13, y=1.01,
    )
    return _save(fig, out)


# ===========================================================================
# TRAINING PLOTS (called from training.py)
# ===========================================================================

def plot_training_loss(history: dict, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=_figsize(12, 4))

    # Loss
    ax = axes[0]
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="train", color="steelblue")
    ax.plot(epochs, history["val_loss"],   label="val",   color="coral")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (delta z-score)")
    ax.set_title("Training loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Learning rate
    ax = axes[1]
    ax.plot(epochs, history["lr"], color="purple")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_title("Learning rate schedule")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    fig.suptitle("StepPredictor training dynamics", fontsize=13)
    return _save(fig, out)


# ===========================================================================
# MASTER FUNCTION — generate all evaluation plots
# ===========================================================================

def make_all_eval_plots(
    paths:        Sequence[PathResult],
    feature_mean: np.ndarray,
    feature_std:  np.ndarray,
    out_dir:      Path,
    n_samples:    int = 6,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    print("  [1/15] Step MSE bar chart ...")
    saved.append(plot_step_mse_bar(paths, out_dir / "01_step_mse_bar.png"))

    print("  [2/15] Feature MSE bar chart ...")
    saved.append(plot_feature_mse_bar(paths, out_dir / "02_feature_mse_bar.png"))

    print("  [3/15] MSE heatmaps (step x feature) ...")
    saved.append(plot_mse_heatmaps(paths, out_dir / "03_mse_heatmaps.png"))

    print("  [4/15] Error boxplots ...")
    saved.append(plot_error_boxplots(paths, out_dir / "04_error_boxplots.png"))

    print("  [5/15] Error CDF ...")
    saved.append(plot_error_cdf(paths, out_dir / "05_error_cdf.png"))

    print("  [6/15] Violin plots per step ...")
    saved.append(plot_error_violin(paths, out_dir / "06_error_violin.png"))

    print("  [7/15] Scatter pred vs actual ...")
    saved.append(plot_scatter_pred_vs_actual(paths, out_dir / "07_scatter_pred_actual.png"))

    print("  [8/15] R² per feature ...")
    saved.append(plot_r2_bar(paths, out_dir / "08_r2_bar.png"))

    print("  [9/15] Error histograms ...")
    saved.append(plot_error_histograms(paths, out_dir / "09_error_histograms.png"))

    print("  [10/15] Average trajectory profile ...")
    saved.append(plot_average_trajectory(paths, feature_mean, feature_std,
                                         out_dir / "10_average_trajectory.png"))

    print("  [11/15] Cumulative raw error per step ...")
    saved.append(plot_cumulative_raw_error(paths, feature_mean, feature_std,
                                            out_dir / "11_cumulative_raw_error.png"))

    print("  [12/15] Lat/lon endpoint scatter ...")
    saved.append(plot_latlon_scatter(paths, feature_mean, feature_std,
                                      out_dir / "12_latlon_scatter.png"))

    print("  [13/17] Sample trajectory plots ...")
    saved.append(plot_sample_trajectories(paths, feature_mean, feature_std,
                                           n_samples, out_dir / "13_sample_trajectories.png"))

    print("  [14/17] Full sequence — 10 best samples (past + future) ...")
    saved.append(plot_full_sequence(
        paths, feature_mean, feature_std,
        out_dir / "14_full_sequence_best10.png",
        n_samples=10, mode="best",
    ))

    print("  [14b] 3D trajectories — 6 best samples ...")
    saved.append(plot_3d_trajectories(
        paths, feature_mean, feature_std,
        out_dir / "14b_3d_trajectories_best6.png",
        n_samples=6, mode="best",
    ))

    print("  [15/17] Summary table ...")
    saved.append(plot_summary_table(paths, out_dir / "15_summary_table.png"))

    print("  [16/17] CSV export ...")
    saved.append(save_metrics_csv(paths, out_dir / "16_metrics_summary.csv"))

    # Voice showcase — generated for every path that carries transcriptions
    voice_paths = [p for p in paths if p.transcriptions is not None]
    for vp in voice_paths:
        label_slug = vp.label.replace(" ", "_").replace(":", "").replace("/", "_")
        print(f"  [17/17] Voice showcase ({vp.label}) ...")
        saved.append(plot_voice_showcase(
            vp, feature_mean, feature_std,
            out_dir / f"17_voice_showcase_{label_slug}.png",
            n_samples=min(n_samples, 4),
            mode="best",
        ))

    print("  Done.")
    return saved
