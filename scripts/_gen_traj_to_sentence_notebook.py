"""One-shot script: generate notebooks/from_traj_to_sentence.ipynb"""
import json
from pathlib import Path

OUT = Path(__file__).parents[1] / "notebooks" / "from_traj_to_sentence.ipynb"

cells = []


def md(src: str) -> dict:
    return {"cell_type": "markdown", "id": f"md{len(cells)}", "metadata": {}, "source": src}


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": f"c{len(cells)}",
        "metadata": {},
        "outputs": [],
        "source": src,
    }


# ── Cell 0 — title ────────────────────────────────────────────────────────────
cells.append(md(
    "# Trajectory → ATC sentence retrieval\n"
    "For each random trajectory from the **training set**, this notebook:\n"
    "1. Plots **altitude vs time** and **lat/lon map** "
    "(visible context in blue, hidden steps in red)\n"
    "2. Shows the **ground-truth** ATC transcription and audio duration\n"
    "3. Shows the **retrieved** transcription found by kNN in voice embedding space"
))

# ── Cell 1 — imports ──────────────────────────────────────────────────────────
cells.append(code(
    "import json\n"
    "import random\n"
    "import warnings\n"
    "from pathlib import Path\n"
    "\n"
    "import h5py\n"
    "import matplotlib.pyplot as plt\n"
    "import numpy as np\n"
    "\n"
    "warnings.filterwarnings('ignore')\n"
    "\n"
    "from joint_embedding_voice2traj.training.next_sentence_prediction import (\n"
    "    NSPConfig,\n"
    "    VoiceRetrievalPipeline,\n"
    ")"
))

# ── Cell 2 — config + pipeline ────────────────────────────────────────────────
cells.append(code(
    "# Runtime config\n"
    "class RunConfig(NSPConfig):\n"
    "    TOP_K: int           = 1\n"
    "    DISTANCE_METRIC: str = 'cosine'   # 'cosine' | 'l2'\n"
    "    USE_FFNN_PROJ: bool  = True        # True: FFNN+RealNVP  |  False: double RealNVP\n"
    "\n"
    "N_CONTEXT = 10   # visible timesteps (0-9)\n"
    "N_HIDDEN  = 4    # masked timesteps  (10-13)\n"
    "\n"
    "pipeline = VoiceRetrievalPipeline(cfg=RunConfig)\n"
    "print('Pipeline ready.')"
))

# ── Cell 3 — helpers ──────────────────────────────────────────────────────────
helpers = (
    "def available_towers(cfg=RunConfig):\n"
    "    \"\"\"Return towers that have trajectory embedding files on disk.\"\"\"\n"
    "    return [\n"
    "        t for t in cfg.TOWERS\n"
    "        if (cfg.TRAJ_EMBEDDING_DIR / t / 'embeddings.npy').exists()\n"
    "    ]\n"
    "\n"
    "\n"
    "def load_random_sample(tower, cfg=RunConfig, rng=None):\n"
    "    \"\"\"\n"
    "    Pick one random sample from *tower*.\n"
    "\n"
    "    Returns\n"
    "    -------\n"
    "    traj_emb   : (14, 128) float32  MAE encoder output\n"
    "    raw_feat   : (14, 6)  float32  [lon, lat, alt, vel, track, vrate]\n"
    "    timestamps : (14,)   float64  Unix seconds\n"
    "    sample_idx : int\n"
    "    callsign   : str\n"
    "    icao24     : str\n"
    "    \"\"\"\n"
    "    if rng is None:\n"
    "        rng = random.Random()\n"
    "    embs = np.load(cfg.TRAJ_EMBEDDING_DIR / tower / 'embeddings.npy')\n"
    "    meta = np.load(cfg.TRAJ_EMBEDDING_DIR / tower / 'metadata.npz', allow_pickle=True)\n"
    "    i = rng.randrange(len(embs))\n"
    "    return (\n"
    "        embs[i].astype(np.float32),\n"
    "        meta['raw_features'][i].astype(np.float32),\n"
    "        meta['timestamps'][i].astype(np.float64),\n"
    "        int(meta['sample_indices'][i]),\n"
    "        str(meta['callsigns'][i]),\n"
    "        str(meta['icao24'][i]),\n"
    "    )\n"
    "\n"
    "\n"
    "def _decode_meta(raw):\n"
    "    if isinstance(raw, (bytes, bytearray)): return json.loads(raw.decode('utf-8'))\n"
    "    if isinstance(raw, str):                return json.loads(raw)\n"
    "    if hasattr(raw, 'decode'):              return json.loads(raw.decode('utf-8'))\n"
    "    if hasattr(raw, 'item'):\n"
    "        inner = raw.item()\n"
    "        return json.loads(inner.decode('utf-8') if isinstance(inner, (bytes, bytearray)) else str(inner))\n"
    "    return json.loads(str(raw))\n"
    "\n"
    "\n"
    "def find_voice_meta(sample_idx, tower, cfg=RunConfig):\n"
    "    \"\"\"Return the voice metadata dict for *sample_idx*, or None.\"\"\"\n"
    "    h5 = cfg.VOICE_EMBEDDING_DIR / f'{tower}_embeddings_{cfg.VOICE_MODEL}_meanpooled.h5'\n"
    "    if not h5.exists():\n"
    "        return None\n"
    "    with h5py.File(h5, 'r') as f:\n"
    "        indices = np.array(f['sample_indices'][:])\n"
    "        matches = np.where(indices == sample_idx)[0]\n"
    "        if len(matches) == 0:\n"
    "            return None\n"
    "        raw = f['metadata_json'][int(matches[0])]\n"
    "    try:\n"
    "        return _decode_meta(raw)\n"
    "    except Exception:\n"
    "        return None\n"
    "\n"
    "\n"
    "def _wrap(text, width=36):\n"
    "    \"\"\"Naive word-wrap at *width* characters.\"\"\"\n"
    "    words, lines, line, n = text.split(), [], [], 0\n"
    "    for w in words:\n"
    "        if n + len(w) + 1 > width:\n"
    "            lines.append(' '.join(line)); line, n = [w], len(w)\n"
    "        else:\n"
    "            line.append(w); n += len(w) + 1\n"
    "    if line: lines.append(' '.join(line))\n"
    "    return '\\n'.join(lines) if lines else text\n"
    "\n"
    "\n"
    "def plot_sample(raw_feat, timestamps, sample_idx, tower,\n"
    "                callsign, icao24, voice_meta, retrieved, axes, title_prefix=''):\n"
    "    \"\"\"\n"
    "    Fill three axes for one trajectory.\n"
    "    axes[0] altitude vs time | axes[1] lat/lon | axes[2] text info\n"
    "    \"\"\"\n"
    "    ax_alt, ax_map, ax_txt = axes\n"
    "\n"
    "    lon = raw_feat[:, 0]; lat = raw_feat[:, 1]; alt = raw_feat[:, 2]\n"
    "    t_rel = timestamps - timestamps[0]   # seconds from first point\n"
    "\n"
    "    COL_VIS = '#457b9d'; COL_HID = '#e63946'\n"
    "\n"
    "    # -- Altitude vs time -----------------------------------------------\n"
    "    ax_alt.plot(t_rel[:N_CONTEXT], alt[:N_CONTEXT],\n"
    "                'o-', color=COL_VIS, lw=2, ms=5, label='visible (0-9)')\n"
    "    ax_alt.plot(t_rel[N_CONTEXT:], alt[N_CONTEXT:],\n"
    "                's--', color=COL_HID, lw=2, ms=5, label='hidden (10-13)')\n"
    "    ax_alt.axvline((t_rel[N_CONTEXT - 1] + t_rel[N_CONTEXT]) / 2,\n"
    "                   color='gray', ls=':', lw=1.2)\n"
    "    ax_alt.set_xlabel('Time (s)'); ax_alt.set_ylabel('Altitude (ft)')\n"
    "    ax_alt.set_title(f'{title_prefix}Altitude vs time')\n"
    "    ax_alt.legend(fontsize=8); ax_alt.grid(True, alpha=0.3)\n"
    "\n"
    "    # -- Lat / Lon map --------------------------------------------------\n"
    "    ax_map.plot(lon[:N_CONTEXT], lat[:N_CONTEXT],\n"
    "                'o-', color=COL_VIS, lw=2, ms=5, label='visible')\n"
    "    ax_map.plot(lon[N_CONTEXT:], lat[N_CONTEXT:],\n"
    "                's--', color=COL_HID, lw=2, ms=5, label='hidden')\n"
    "    ax_map.plot(lon[0],  lat[0],  '^', color='#2a9d8f', ms=10, zorder=5, label='start')\n"
    "    ax_map.plot(lon[-1], lat[-1], 'X', color='#f4a261', ms=10, zorder=5, label='end')\n"
    "    ax_map.set_xlabel('Longitude'); ax_map.set_ylabel('Latitude')\n"
    "    ax_map.set_title(f'{title_prefix}Trajectory (lat/lon)')\n"
    "    ax_map.legend(fontsize=8); ax_map.grid(True, alpha=0.3)\n"
    "\n"
    "    # -- Text panel -----------------------------------------------------\n"
    "    ax_txt.axis('off')\n"
    "    gt_text  = (voice_meta or {}).get('transcription_text', '—')\n"
    "    duration = None\n"
    "    for key in ('duration_s', 'audio_duration_s', 'clip_duration_s'):\n"
    "        duration = (voice_meta or {}).get(key)\n"
    "        if duration is not None: break\n"
    "    dur_str   = f'{duration:.1f} s' if duration is not None else 'N/A'\n"
    "    paired    = '✓ paired' if voice_meta else '✗ not paired'\n"
    "    ret_text  = retrieved.transcriptions[0] if retrieved else '—'\n"
    "    ret_dist  = f'{retrieved.distances[0]:.4f}' if retrieved else '—'\n"
    "    ret_tower = retrieved.towers[0] if retrieved else '—'\n"
    "\n"
    "    info = (\n"
    "        f'sample   : {sample_idx}\\n'\n"
    "        f'tower    : {tower}\\n'\n"
    "        f'icao24   : {icao24}   cs: {callsign}\\n'\n"
    "        f'voice    : {paired}\\n'\n"
    "        f'\\n'\n"
    "        f'Ground truth\\n'\n"
    "        f'────────────\\n'\n"
    "        f'Duration : {dur_str}\\n'\n"
    "        f'Text     : {_wrap(gt_text)}\\n'\n"
    "        f'\\n'\n"
    "        f'Retrieved (kNN · {RunConfig.DISTANCE_METRIC})\\n'\n"
    "        f'────────────\\n'\n"
    "        f'Distance : {ret_dist}\\n'\n"
    "        f'Tower    : {ret_tower}\\n'\n"
    "        f'Text     : {_wrap(ret_text)}'\n"
    "    )\n"
    "    ax_txt.text(\n"
    "        0.04, 0.97, info, transform=ax_txt.transAxes,\n"
    "        va='top', ha='left', fontsize=8.5, family='monospace',\n"
    "        bbox=dict(boxstyle='round,pad=0.6', fc='#f8f9fa', ec='#ced4da', lw=1),\n"
    "    )\n"
    "    ax_txt.set_title(f'{title_prefix}Info')\n"
    "\n"
    "\n"
    "towers_avail = available_towers()\n"
    "print(f'Available towers ({len(towers_avail)}): {towers_avail}')"
)
cells.append(code(helpers))

# ── Cell 4 — markdown separator ───────────────────────────────────────────────
cells.append(md("---\n## 5 random samples from the training set"))

# ── Cell 5 — 5 samples ────────────────────────────────────────────────────────
cells.append(code(
    "N_SAMPLES = 5\n"
    "rng = random.Random(42)\n"
    "\n"
    "fig, all_axes = plt.subplots(\n"
    "    N_SAMPLES, 3,\n"
    "    figsize=(20, 5.5 * N_SAMPLES),\n"
    "    gridspec_kw={'wspace': 0.38, 'hspace': 0.55},\n"
    ")\n"
    "fig.suptitle(\n"
    "    'Trajectory → Voice Transcription Retrieval  '\n"
    "    '(training set · 5 random samples)',\n"
    "    fontsize=14, y=1.01,\n"
    ")\n"
    "\n"
    "for row_i in range(N_SAMPLES):\n"
    "    tower = rng.choice(towers_avail)\n"
    "    traj_emb, raw_feat, ts, sidx, callsign, icao24 = load_random_sample(tower, rng=rng)\n"
    "    vm     = find_voice_meta(sidx, tower)\n"
    "    result = pipeline.retrieve(traj_emb, top_k=1)[0]\n"
    "    plot_sample(\n"
    "        raw_feat, ts, sidx, tower,\n"
    "        callsign, icao24, vm, result,\n"
    "        axes=all_axes[row_i],\n"
    "        title_prefix=f'[{row_i + 1}] ',\n"
    "    )\n"
    "\n"
    "plt.show()"
))

# ── Cell 6 — markdown separator ───────────────────────────────────────────────
cells.append(md(
    "---\n"
    "## Random sample generator\n"
    "**Re-run this cell** to visualize a new random trajectory."
))

# ── Cell 7 — generator ────────────────────────────────────────────────────────
cells.append(code(
    "# Re-run this cell to pick a new random trajectory\n"
    "tower = random.choice(towers_avail)\n"
    "\n"
    "traj_emb, raw_feat, ts, sample_idx, callsign, icao24 = load_random_sample(tower)\n"
    "vm     = find_voice_meta(sample_idx, tower)\n"
    "result = pipeline.retrieve(traj_emb, top_k=1)[0]\n"
    "\n"
    "fig, axes = plt.subplots(1, 3, figsize=(20, 5), gridspec_kw={'wspace': 0.38})\n"
    "fig.suptitle(\n"
    "    f'Random trajectory — tower: {tower}  |  '\n"
    "    f'sample: {sample_idx}  |  callsign: {callsign}  |  icao24: {icao24}',\n"
    "    fontsize=11, y=1.03,\n"
    ")\n"
    "plot_sample(raw_feat, ts, sample_idx, tower, callsign, icao24, vm, result, axes=axes)\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    },
    "cells": cells,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Written: {OUT}")
