"""
Generate visualization_proj_traj_features.ipynb and
         visualization_proj_joint_space.ipynb
using nbformat so we don't have to escape JSON by hand.
"""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def md(text: str):
    return nbf.v4.new_markdown_cell(text)

def code(text: str):
    return nbf.v4.new_code_cell(text)

def nb_save(nb, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"  Written: {path}")


# ═════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 1 — Trajectory features UMAP
# ═════════════════════════════════════════════════════════════════════════════

def make_traj_features_nb() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }
    cells = []

    cells.append(md(
        "# Trajectory Features — UMAP Visualization\n"
        "UMAP projection of pre-trained MAE trajectory encoder outputs "
        "(`D:/joint_dataset_traj_embedding`).  \n"
        "Embeddings are *mean-pooled* over the 14 timesteps → shape (N, 128).  \n"
        "Coloring: tower · altitude · velocity · vertical rate · heading · "
        "flight phase · turn direction · ATC keywords from paired voice."
    ))

    # ── 0. Imports & config ─────────────────────────────────────────────────
    cells.append(code(
        "import json\n"
        "import sys\n"
        "from pathlib import Path\n"
        "\n"
        "import h5py\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import matplotlib.patches as mpatches\n"
        "import plotly.graph_objects as go\n"
        "import umap\n"
        "\n"
        "sys.path.insert(0, str(Path('..') / 'src'))\n"
        "\n"
        "TRAJ_EMBEDDING_DIR  = Path('D:/joint_dataset_traj_embedding')\n"
        "VOICE_EMBEDDING_DIR = Path('D:/joint_dataset_voice_embedding')\n"
        "VOICE_TRAJ_DIR      = Path('D:/joint_dataset_voice_traj_v2')\n"
        "\n"
        "RESULTS_DIR = Path('../results/traj_features_projections')\n"
        "RESULTS_DIR.mkdir(parents=True, exist_ok=True)\n"
        "\n"
        "TOWERS = [\n"
        "    'knuq_gnd_twr', 'koak_del_gnd_twr', 'koak_norcal_app',\n"
        "    'ksfo_del_gnd_alt__twr_alt__2', 'ksfo_koak_norcal_dep',\n"
        "    'ksfo_norcal_app2_l', 'ksjc_del_gnd', 'ksjc_twr2',\n"
        "]\n"
        "PALETTE = ['#e6194b','#3cb44b','#4363d8','#f58231',\n"
        "           '#911eb4','#42d4f4','#f032e6','#bfef45']\n"
        "TOWER_COLOR = {t: PALETTE[i] for i, t in enumerate(TOWERS)}\n"
    ))

    # ── 1. Load all traj embeddings ─────────────────────────────────────────
    cells.append(md("## 1 — Load trajectory embeddings & metadata"))

    cells.append(code(
        "all_embs    = []   # (N, 14, 128) — full encoder output per tower\n"
        "all_meta    = []   # list of dicts per sample\n"
        "tower_labels = []\n"
        "all_sample_indices = []\n"
        "all_raw_features   = []   # (N, 14, 6)  [lon,lat,alt,vel,track,vrate]\n"
        "\n"
        "for tower in TOWERS:\n"
        "    emb_path  = TRAJ_EMBEDDING_DIR / tower / 'embeddings.npy'\n"
        "    meta_path = TRAJ_EMBEDDING_DIR / tower / 'metadata.npz'\n"
        "    if not emb_path.exists():\n"
        "        print(f'[skip] {tower}')\n"
        "        continue\n"
        "\n"
        "    emb  = np.load(emb_path)                           # (N, 14, 128)\n"
        "    meta = np.load(meta_path, allow_pickle=True)\n"
        "    raw  = meta['raw_features']                        # (N, 14, 6)\n"
        "    sidx = meta['sample_indices']                      # (N,)\n"
        "    icao = meta['icao24'].tolist()\n"
        "    cs   = meta['callsigns'].tolist()\n"
        "\n"
        "    all_embs.append(emb)\n"
        "    all_raw_features.append(raw)\n"
        "    all_sample_indices.extend(sidx.tolist())\n"
        "    tower_labels.extend([tower] * len(emb))\n"
        "\n"
        "    for i in range(len(emb)):\n"
        "        all_meta.append({'icao24': icao[i], 'callsign': cs[i],\n"
        "                         'tower': tower, 'sample_index': int(sidx[i])})\n"
        "    print(f'{tower}: {len(emb):,} samples')\n"
        "\n"
        "embs_full    = np.concatenate(all_embs,         axis=0)  # (N, 14, 128)\n"
        "raw_features = np.concatenate(all_raw_features, axis=0)  # (N, 14, 6)\n"
        "tower_labels = np.array(tower_labels)\n"
        "sample_indices = np.array(all_sample_indices)\n"
        "\n"
        "# Mean-pool over time: (N, 128)\n"
        "embs_mean = embs_full.mean(axis=1)\n"
        "# Flattened: (N, 1792)\n"
        "embs_flat = embs_full.reshape(len(embs_full), -1)\n"
        "\n"
        "# Raw feature aliases  [lon,lat,alt,vel,track,vrate]\n"
        "feat_mean_alt   = np.nanmean(raw_features[:, :, 2], axis=1)\n"
        "feat_mean_vel   = np.nanmean(raw_features[:, :, 3], axis=1)\n"
        "feat_mean_track = np.nanmean(raw_features[:, :, 4], axis=1)\n"
        "feat_mean_vrate = np.nanmean(raw_features[:, :, 5], axis=1)\n"
        "\n"
        "print(f'\\nTotal: {len(embs_mean):,} trajectories')\n"
        "print(f'embs_mean  shape: {embs_mean.shape}')\n"
        "print(f'embs_flat  shape: {embs_flat.shape}')\n"
    ))

    # ── 2. Load / compute UMAP ──────────────────────────────────────────────
    cells.append(md("## 2 — UMAP computation (mean-pooled 128D)"))

    cells.append(code(
        "UMAP_FILE = RESULTS_DIR / 'umap_traj_meanpool.npz'\n"
        "\n"
        "if UMAP_FILE.exists():\n"
        "    print('Loading cached UMAP projection...')\n"
        "    data   = np.load(UMAP_FILE)\n"
        "    coords = data['coords']   # (N, 2)\n"
        "else:\n"
        "    print('Computing UMAP (mean-pooled 128D) ...')\n"
        "    reducer = umap.UMAP(\n"
        "        n_neighbors=15, min_dist=0.1, metric='cosine',\n"
        "        random_state=42, verbose=True,\n"
        "    )\n"
        "    coords = reducer.fit_transform(embs_mean).astype(np.float32)\n"
        "    np.savez(UMAP_FILE, coords=coords)\n"
        "    print(f'Saved -> {UMAP_FILE}')\n"
        "\n"
        "print(f'coords shape: {coords.shape}')\n"
    ))

    # ── 3. Tower ─────────────────────────────────────────────────────────────
    cells.append(md("## 3 — UMAP colored by tower"))

    cells.append(code(
        "fig, ax = plt.subplots(figsize=(13, 8))\n"
        "colors = [TOWER_COLOR[t] for t in tower_labels]\n"
        "ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=4, alpha=0.6, linewidths=0)\n"
        "patches = [mpatches.Patch(color=TOWER_COLOR[t], label=t) for t in TOWERS]\n"
        "ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)\n"
        "ax.set_title('Trajectory embeddings UMAP — by tower')\n"
        "ax.set_xlabel('UMAP-1'); ax.set_ylabel('UMAP-2')\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'umap_by_tower.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 4. Physical features ─────────────────────────────────────────────────
    cells.append(md("## 4 — UMAP colored by physical trajectory features"))

    cells.append(code(
        "FEAT_CONFIGS = [\n"
        "    ('Mean altitude (m)',        feat_mean_alt,   'plasma',  0,    3000),\n"
        "    ('Mean velocity (m/s)',      feat_mean_vel,   'viridis', 0,    250),\n"
        "    ('Mean track (deg)',         feat_mean_track, 'hsv',     0,    360),\n"
        "    ('Mean vertical rate (m/s)', feat_mean_vrate, 'RdBu_r', -10,   10),\n"
        "]\n"
        "\n"
        "fig, axes = plt.subplots(2, 2, figsize=(18, 14))\n"
        "for ax, (label, vals, cmap, vmin, vmax) in zip(axes.flat, FEAT_CONFIGS):\n"
        "    mask = ~np.isnan(vals)\n"
        "    ax.scatter(coords[~mask, 0], coords[~mask, 1],\n"
        "               c='lightgrey', s=2, alpha=0.2, linewidths=0)\n"
        "    sc = ax.scatter(coords[mask, 0], coords[mask, 1],\n"
        "                    c=vals[mask], cmap=cmap, s=4, alpha=0.6,\n"
        "                    linewidths=0, vmin=vmin, vmax=vmax)\n"
        "    plt.colorbar(sc, ax=ax, label=label)\n"
        "    ax.set_title(f'UMAP — {label}')\n"
        "    ax.set_xlabel('UMAP-1'); ax.set_ylabel('UMAP-2')\n"
        "plt.suptitle('Trajectory UMAP — physical features', fontsize=14)\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'umap_phys_features.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 5. Flight phase & turn direction ─────────────────────────────────────
    cells.append(md("## 5 — Flight phase & turn direction"))

    cells.append(code(
        "def classify_phase(alt_seq, vrate_seq):\n"
        "    alt_mean   = float(np.nanmean(alt_seq))\n"
        "    vrate_mean = float(np.nanmean(vrate_seq))\n"
        "    if alt_mean < 50:       return 'ground'\n"
        "    if vrate_mean >  2.0:   return 'climb'\n"
        "    if vrate_mean < -2.0:   return 'descent'\n"
        "    return 'level'\n"
        "\n"
        "def classify_turn(track_seq, thr=15.0):\n"
        "    valid = track_seq[~np.isnan(track_seq)]\n"
        "    if len(valid) < 2: return 'unknown'\n"
        "    d = ((float(valid[-1]) - float(valid[0]) + 180) % 360) - 180\n"
        "    if d >  thr: return 'right_turn'\n"
        "    if d < -thr: return 'left_turn'\n"
        "    return 'straight'\n"
        "\n"
        "phases    = np.array([classify_phase(raw_features[i,:,2], raw_features[i,:,5])\n"
        "                      for i in range(len(raw_features))])\n"
        "turns     = np.array([classify_turn(raw_features[i,:,4])\n"
        "                      for i in range(len(raw_features))])\n"
        "\n"
        "PHASE_COLORS = {'ground':'#e6194b','climb':'#3cb44b','descent':'#4363d8','level':'#f58231'}\n"
        "TURN_COLORS  = {'left_turn':'#e6194b','right_turn':'#3cb44b',\n"
        "                'straight':'#4363d8','unknown':'#aaaaaa'}\n"
        "\n"
        "for name, arr, cmap_dict in [('Phase', phases, PHASE_COLORS),\n"
        "                              ('Turn',  turns,  TURN_COLORS)]:\n"
        "    vals, cnts = np.unique(arr, return_counts=True)\n"
        "    print(f'{name}:')\n"
        "    for v, c in zip(vals, cnts):\n"
        "        print(f'  {v:<15} {c:>8,}  ({c/len(arr)*100:.1f}%)')\n"
        "    print()\n"
    ))

    cells.append(code(
        "fig, axes = plt.subplots(1, 2, figsize=(20, 8))\n"
        "\n"
        "for ax, (title, arr, cmap_dict) in zip(axes, [\n"
        "    ('Flight phase', phases, PHASE_COLORS),\n"
        "    ('Turn direction', turns, TURN_COLORS),\n"
        "]):\n"
        "    colors = [cmap_dict.get(v, '#cccccc') for v in arr]\n"
        "    ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=4, alpha=0.6, linewidths=0)\n"
        "    patches = [mpatches.Patch(color=c, label=f'{v}  ({(arr==v).sum():,})')\n"
        "               for v, c in cmap_dict.items() if v in arr]\n"
        "    ax.legend(handles=patches, fontsize=9)\n"
        "    ax.set_title(f'UMAP — {title}'); ax.set_xlabel('UMAP-1'); ax.set_ylabel('UMAP-2')\n"
        "\n"
        "plt.suptitle('Trajectory UMAP — flight labels', fontsize=14)\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'umap_flight_labels.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 6. Paired voice keywords ──────────────────────────────────────────────
    cells.append(md(
        "## 6 — UMAP colored by ATC keywords from paired voice\n"
        "Load voice metadata for every paired sample and highlight trajectories "
        "whose matched audio contains specific ATC instructions."
    ))

    cells.append(code(
        "# Build sample_index -> transcription dict from all voice H5 files\n"
        "print('Loading voice transcriptions...')\n"
        "idx2trans: dict = {}\n"
        "\n"
        "for tower in TOWERS:\n"
        "    h5_path = VOICE_EMBEDDING_DIR / f'{tower}_embeddings_whisper_meanpooled.h5'\n"
        "    if not h5_path.exists():\n"
        "        continue\n"
        "    with h5py.File(h5_path, 'r') as f:\n"
        "        v_indices = f['sample_indices'][:]\n"
        "        meta_raw  = f['metadata_json'].asstr(encoding='utf-8')[:]\n"
        "    for sidx, m_str in zip(v_indices, meta_raw):\n"
        "        try:\n"
        "            m = json.loads(m_str)\n"
        "            idx2trans[int(sidx)] = m.get('transcription_text', '')\n"
        "        except Exception:\n"
        "            pass\n"
        "\n"
        "print(f'Loaded {len(idx2trans):,} transcriptions')\n"
        "\n"
        "# Map to trajectory samples\n"
        "transcriptions = np.array([idx2trans.get(int(s), '') for s in sample_indices])\n"
        "paired_mask    = np.array([s in idx2trans for s in sample_indices.tolist()])\n"
        "print(f'Trajectories with paired voice: {paired_mask.sum():,} / {len(paired_mask):,}')\n"
    ))

    cells.append(code(
        "KEYWORDS = [\n"
        "    ('climb',    '#e63946'),\n"
        "    ('descend',  '#457b9d'),\n"
        "    ('maintain', '#2a9d8f'),\n"
        "    ('contact',  '#e9c46a'),\n"
        "    ('cleared',  '#f4a261'),\n"
        "    ('hold',     '#264653'),\n"
        "]\n"
        "\n"
        "n_kw = len(KEYWORDS)\n"
        "ncols = 3\n"
        "nrows = (n_kw + ncols - 1) // ncols\n"
        "fig, axes = plt.subplots(nrows, ncols, figsize=(20, 6 * nrows))\n"
        "\n"
        "for ax, (kw, color) in zip(axes.flat, KEYWORDS):\n"
        "    mask = np.array([kw.lower() in t.lower() for t in transcriptions])\n"
        "    ax.scatter(coords[:, 0], coords[:, 1], c='lightgrey', s=2, alpha=0.2, linewidths=0)\n"
        "    ax.scatter(coords[mask, 0], coords[mask, 1], c=color, s=6, alpha=0.8,\n"
        "               linewidths=0, label=f'\"{kw}\" ({mask.sum():,})')\n"
        "    ax.set_title(f'Keyword: \"{kw}\"'); ax.set_xlabel('UMAP-1'); ax.set_ylabel('UMAP-2')\n"
        "    ax.legend(fontsize=9)\n"
        "\n"
        "# hide unused axes\n"
        "for ax in axes.flat[n_kw:]:\n"
        "    ax.set_visible(False)\n"
        "\n"
        "plt.suptitle('Trajectory UMAP — ATC keywords in paired voice', fontsize=14)\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'umap_voice_keywords.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 7. Descriptive statistics ────────────────────────────────────────────
    cells.append(md("## 7 — Descriptive statistics"))

    cells.append(code(
        "import pandas as pd\n"
        "\n"
        "df = pd.DataFrame({\n"
        "    'tower':      tower_labels,\n"
        "    'alt':        feat_mean_alt,\n"
        "    'vel':        feat_mean_vel,\n"
        "    'track':      feat_mean_track,\n"
        "    'vrate':      feat_mean_vrate,\n"
        "    'phase':      phases,\n"
        "    'turn':       turns,\n"
        "    'callsign':   [m['callsign'] for m in all_meta],\n"
        "    'icao24':     [m['icao24']   for m in all_meta],\n"
        "})\n"
        "\n"
        "print('Samples per tower:')\n"
        "print(df['tower'].value_counts().to_string())\n"
        "print()\n"
        "print(df[['alt','vel','vrate']].describe().round(2).to_string())\n"
    ))

    cells.append(code(
        "fig, axes = plt.subplots(2, 3, figsize=(20, 12))\n"
        "\n"
        "# Samples per tower\n"
        "counts = df['tower'].value_counts().reindex(TOWERS)\n"
        "axes[0,0].bar(range(len(TOWERS)), counts.values,\n"
        "              color=[TOWER_COLOR[t] for t in counts.index])\n"
        "axes[0,0].set_xticks(range(len(TOWERS)))\n"
        "axes[0,0].set_xticklabels([t.replace('_','\\n') for t in TOWERS], fontsize=7)\n"
        "axes[0,0].set_title('Samples per tower'); axes[0,0].set_ylabel('N')\n"
        "\n"
        "# Altitude histogram\n"
        "alt_clean = df['alt'][(df['alt'] > -100) & (df['alt'] < 10000)].dropna()\n"
        "axes[0,1].hist(alt_clean, bins=60, color='steelblue', edgecolor='none')\n"
        "axes[0,1].set_title('Mean altitude distribution (m)')\n"
        "axes[0,1].set_xlabel('Altitude (m)')\n"
        "\n"
        "# Velocity histogram\n"
        "vel_clean = df['vel'][(df['vel'] >= 0) & (df['vel'] < 400)].dropna()\n"
        "axes[0,2].hist(vel_clean, bins=60, color='seagreen', edgecolor='none')\n"
        "axes[0,2].set_title('Mean velocity distribution (m/s)')\n"
        "axes[0,2].set_xlabel('Velocity (m/s)')\n"
        "\n"
        "# Vertical rate histogram\n"
        "vrate_clean = df['vrate'][df['vrate'].abs() < 30].dropna()\n"
        "axes[1,0].hist(vrate_clean, bins=60, color='tomato', edgecolor='none')\n"
        "axes[1,0].set_title('Mean vertical rate (m/s)')\n"
        "axes[1,0].set_xlabel('Vrate (m/s)')\n"
        "\n"
        "# Phase distribution\n"
        "phase_counts = df['phase'].value_counts()\n"
        "axes[1,1].bar(phase_counts.index, phase_counts.values,\n"
        "              color=[PHASE_COLORS.get(p,'grey') for p in phase_counts.index])\n"
        "axes[1,1].set_title('Flight phase distribution')\n"
        "axes[1,1].tick_params(axis='x', rotation=20)\n"
        "\n"
        "# Turn distribution\n"
        "turn_counts = df['turn'].value_counts()\n"
        "axes[1,2].bar(turn_counts.index, turn_counts.values,\n"
        "              color=[TURN_COLORS.get(t,'grey') for t in turn_counts.index])\n"
        "axes[1,2].set_title('Turn direction distribution')\n"
        "axes[1,2].tick_params(axis='x', rotation=20)\n"
        "\n"
        "plt.suptitle('Trajectory feature statistics', fontsize=14)\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'stats_traj.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 8. Interactive Plotly ─────────────────────────────────────────────────
    cells.append(md("## 8 — Interactive Plotly (hover → metadata)"))

    cells.append(code(
        "hover_texts = [\n"
        "    (f'<b>Tower:</b> {tower_labels[i]}<br>'\n"
        "     f'<b>Phase:</b> {phases[i]} | <b>Turn:</b> {turns[i]}<br>'\n"
        "     f'<b>Alt:</b> {feat_mean_alt[i]:.0f} m  '\n"
        "     f'<b>Vel:</b> {feat_mean_vel[i]:.1f} m/s<br>'\n"
        "     f'<b>Callsign:</b> {all_meta[i][\"callsign\"]}  '\n"
        "     f'<b>ICAO24:</b> {all_meta[i][\"icao24\"]}')\n"
        "    for i in range(len(coords))\n"
        "]\n"
        "\n"
        "traces = []\n"
        "for tower in TOWERS:\n"
        "    mask = tower_labels == tower\n"
        "    traces.append(go.Scatter(\n"
        "        x=coords[mask, 0], y=coords[mask, 1],\n"
        "        mode='markers', name=tower,\n"
        "        marker=dict(size=4, color=TOWER_COLOR[tower], opacity=0.7),\n"
        "        text=np.array(hover_texts)[mask],\n"
        "        hovertemplate='%{text}<extra></extra>',\n"
        "    ))\n"
        "\n"
        "fig_plotly = go.Figure(traces)\n"
        "fig_plotly.update_layout(\n"
        "    title='Trajectory embeddings UMAP — interactive',\n"
        "    xaxis_title='UMAP-1', yaxis_title='UMAP-2',\n"
        "    width=1100, height=700,\n"
        ")\n"
        "fig_plotly.show()\n"
    ))

    nb.cells = cells
    return nb


# ═════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 2 — Joint space analysis
# ═════════════════════════════════════════════════════════════════════════════

def make_joint_space_nb() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }
    cells = []

    cells.append(md(
        "# Joint Embedding Space — Analysis\n"
        "Visualize and measure the alignment of voice and trajectory embeddings "
        "projected through the trained contrastive FFNN projectors.\n\n"
        "**Pipeline:**  \n"
        "- Load `best.pt` checkpoint (trained projectors)  \n"
        "- Project paired (voice 1280D, traj 1792D) → joint space (2048D, L2-normalized)  \n"
        "- UMAP: voice-only · traj-only · combined (both modalities)  \n"
        "- Alignment metrics: cosine similarity, R@K, per-tower breakdown"
    ))

    # ── 0. Imports & setup ───────────────────────────────────────────────────
    cells.append(code(
        "import json\n"
        "import sys\n"
        "from pathlib import Path\n"
        "\n"
        "import h5py\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import matplotlib.patches as mpatches\n"
        "import matplotlib.lines as mlines\n"
        "import plotly.graph_objects as go\n"
        "import pandas as pd\n"
        "import torch\n"
        "import torch.nn.functional as F\n"
        "import umap\n"
        "\n"
        "sys.path.insert(0, str(Path('..') / 'src'))\n"
        "from joint_embedding_voice2traj.model.ffnn_contrastive import FFNN\n"
        "from joint_embedding_voice2traj.training.contrastive_learning.config_contrastive import ContrastiveConfig as Cfg\n"
        "\n"
        "RESULTS_DIR = Path('../results/joint_space_projections')\n"
        "RESULTS_DIR.mkdir(parents=True, exist_ok=True)\n"
        "\n"
        "CKPT_PATH   = Path('../checkpoints/contrastive/best.pt')\n"
        "PALETTE = ['#e6194b','#3cb44b','#4363d8','#f58231',\n"
        "           '#911eb4','#42d4f4','#f032e6','#bfef45']\n"
        "TOWER_COLOR = {t: PALETTE[i] for i, t in enumerate(Cfg.TOWERS)}\n"
        "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
        "print(f'Device: {DEVICE}')\n"
    ))

    # ── 1. Load projectors ───────────────────────────────────────────────────
    cells.append(md("## 1 — Load trained projectors"))

    cells.append(code(
        "ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)\n"
        "print(f'Checkpoint epoch: {ckpt[\"epoch\"]}  |  best val loss: {ckpt[\"val_loss\"]:.4f}')\n"
        "\n"
        "voice_proj = FFNN(\n"
        "    input_dim=Cfg.VOICE_DIM, output_dim=Cfg.JOINT_DIM,\n"
        "    hidden_dims=[Cfg.HIDDEN_DIM], dropout=0.0,   # no dropout at inference\n"
        ").eval().to(DEVICE)\n"
        "traj_proj = FFNN(\n"
        "    input_dim=Cfg.TRAJ_DIM, output_dim=Cfg.JOINT_DIM,\n"
        "    hidden_dims=[Cfg.HIDDEN_DIM], dropout=0.0,\n"
        ").eval().to(DEVICE)\n"
        "\n"
        "voice_proj.load_state_dict(ckpt['voice_proj'])\n"
        "traj_proj.load_state_dict(ckpt['traj_proj'])\n"
        "print('Projectors loaded.')\n"
        "print(f'  Voice proj: {sum(p.numel() for p in voice_proj.parameters()):,} params')\n"
        "print(f'  Traj  proj: {sum(p.numel() for p in traj_proj.parameters()):,} params')\n"
    ))

    # ── 2. Load & align pairs ────────────────────────────────────────────────
    cells.append(md("## 2 — Load & align paired embeddings"))

    cells.append(code(
        "voice_list, traj_list = [], []\n"
        "tower_labels_list = []\n"
        "meta_list = []\n"
        "\n"
        "for tower in Cfg.TOWERS:\n"
        "    voice_path = Cfg.VOICE_EMBEDDING_DIR / f'{tower}_embeddings_whisper_meanpooled.h5'\n"
        "    traj_emb_path  = Cfg.TRAJ_EMBEDDING_DIR / tower / 'embeddings.npy'\n"
        "    traj_meta_path = Cfg.TRAJ_EMBEDDING_DIR / tower / 'metadata.npz'\n"
        "\n"
        "    if not voice_path.exists() or not traj_emb_path.exists():\n"
        "        print(f'[skip] {tower}')\n"
        "        continue\n"
        "\n"
        "    with h5py.File(voice_path, 'r') as f:\n"
        "        v_emb     = np.array(f['embeddings'][:],      dtype=np.float32)\n"
        "        v_indices = np.array(f['sample_indices'][:],  dtype=int)\n"
        "        v_meta    = f['metadata_json'].asstr(encoding='utf-8')[:]\n"
        "\n"
        "    t_emb_full = np.load(traj_emb_path)                    # (N, 14, 128)\n"
        "    t_meta     = np.load(traj_meta_path, allow_pickle=True)\n"
        "    t_indices  = t_meta['sample_indices'].astype(int)\n"
        "    t_raw      = t_meta['raw_features']                    # (N, 14, 6)\n"
        "\n"
        "    t_idx2row = {int(idx): r for r, idx in enumerate(t_indices)}\n"
        "\n"
        "    for v_row, s_idx in enumerate(v_indices):\n"
        "        t_row = t_idx2row.get(int(s_idx))\n"
        "        if t_row is None:\n"
        "            continue\n"
        "        voice_list.append(v_emb[v_row])\n"
        "        traj_list.append(t_emb_full[t_row].flatten())     # 14*128=1792\n"
        "        tower_labels_list.append(tower)\n"
        "        try:\n"
        "            m = json.loads(v_meta[v_row])\n"
        "        except Exception:\n"
        "            m = {}\n"
        "        m['tower'] = tower\n"
        "        m['sample_index'] = int(s_idx)\n"
        "        meta_list.append(m)\n"
        "    print(f'  {tower}: {len(voice_list):,} pairs so far')\n"
        "\n"
        "voice_embs   = np.stack(voice_list,  axis=0).astype(np.float32)  # (N, 1280)\n"
        "traj_embs    = np.stack(traj_list,   axis=0).astype(np.float32)  # (N, 1792)\n"
        "tower_labels = np.array(tower_labels_list)\n"
        "N = len(voice_embs)\n"
        "print(f'\\nTotal pairs: {N:,}')\n"
    ))

    # ── 3. Project into joint space ──────────────────────────────────────────
    cells.append(md("## 3 — Project into joint space (L2-normalized)"))

    cells.append(code(
        "BATCH = 4096\n"
        "\n"
        "@torch.no_grad()\n"
        "def project_batched(model, arr: np.ndarray, batch: int = BATCH) -> np.ndarray:\n"
        "    out = []\n"
        "    for s in range(0, len(arr), batch):\n"
        "        x = torch.from_numpy(arr[s:s+batch]).to(DEVICE)\n"
        "        p = F.normalize(model(x), p=2, dim=1)\n"
        "        out.append(p.cpu().numpy())\n"
        "    return np.concatenate(out, axis=0)\n"
        "\n"
        "print('Projecting voice embeddings...')\n"
        "voice_proj_embs = project_batched(voice_proj, voice_embs)  # (N, 2048)\n"
        "print('Projecting traj  embeddings...')\n"
        "traj_proj_embs  = project_batched(traj_proj,  traj_embs)   # (N, 2048)\n"
        "\n"
        "print(f'voice_proj_embs: {voice_proj_embs.shape}')\n"
        "print(f'traj_proj_embs:  {traj_proj_embs.shape}')\n"
        "\n"
        "# Save projections\n"
        "np.savez(\n"
        "    RESULTS_DIR / 'joint_projections.npz',\n"
        "    voice=voice_proj_embs,\n"
        "    traj=traj_proj_embs,\n"
        "    tower_labels=tower_labels,\n"
        ")\n"
        "print(f'Saved -> {RESULTS_DIR}/joint_projections.npz')\n"
    ))

    # ── 4. Alignment metrics ─────────────────────────────────────────────────
    cells.append(md("## 4 — Alignment metrics"))

    cells.append(code(
        "# Cosine similarity for positive pairs (already L2-normalized)\n"
        "pos_sim = (voice_proj_embs * traj_proj_embs).sum(axis=1)   # (N,)\n"
        "\n"
        "# Sample negative pairs (random shuffled traj)\n"
        "rng = np.random.default_rng(42)\n"
        "shuf = rng.permutation(N)\n"
        "neg_sim = (voice_proj_embs * traj_proj_embs[shuf]).sum(axis=1)\n"
        "\n"
        "print('=== Positive pair cosine similarity ===')\n"
        "print(f'  mean  = {pos_sim.mean():.4f}')\n"
        "print(f'  std   = {pos_sim.std():.4f}')\n"
        "print(f'  p5    = {np.percentile(pos_sim,  5):.4f}')\n"
        "print(f'  p50   = {np.percentile(pos_sim, 50):.4f}')\n"
        "print(f'  p95   = {np.percentile(pos_sim, 95):.4f}')\n"
        "print()\n"
        "print('=== Negative pair cosine similarity ===')\n"
        "print(f'  mean  = {neg_sim.mean():.4f}')\n"
        "print(f'  std   = {neg_sim.std():.4f}')\n"
        "print()\n"
        "print(f'Gap (pos_mean - neg_mean): {pos_sim.mean() - neg_sim.mean():.4f}')\n"
    ))

    cells.append(code(
        "fig, axes = plt.subplots(1, 2, figsize=(16, 6))\n"
        "\n"
        "# Global distribution\n"
        "bins = np.linspace(-1, 1, 80)\n"
        "axes[0].hist(neg_sim, bins=bins, alpha=0.5, color='steelblue',\n"
        "             label=f'Negatives  mean={neg_sim.mean():.3f}', density=True)\n"
        "axes[0].hist(pos_sim, bins=bins, alpha=0.7, color='tomato',\n"
        "             label=f'Positives  mean={pos_sim.mean():.3f}', density=True)\n"
        "axes[0].axvline(neg_sim.mean(), color='steelblue', ls='--', lw=1.5)\n"
        "axes[0].axvline(pos_sim.mean(), color='tomato',    ls='--', lw=1.5)\n"
        "axes[0].set_xlabel('Cosine similarity'); axes[0].set_ylabel('Density')\n"
        "axes[0].set_title('Positive vs Negative cosine similarity')\n"
        "axes[0].legend()\n"
        "\n"
        "# Per-tower mean positive similarity\n"
        "tower_sims = {t: pos_sim[tower_labels == t].mean() for t in Cfg.TOWERS\n"
        "              if (tower_labels == t).any()}\n"
        "axes[1].bar(range(len(tower_sims)), list(tower_sims.values()),\n"
        "            color=[TOWER_COLOR[t] for t in tower_sims])\n"
        "axes[1].set_xticks(range(len(tower_sims)))\n"
        "axes[1].set_xticklabels([t.replace('_','\\n') for t in tower_sims], fontsize=7)\n"
        "axes[1].axhline(pos_sim.mean(), color='black', ls='--', lw=1, label='global mean')\n"
        "axes[1].set_title('Mean positive cosine similarity per tower')\n"
        "axes[1].set_ylabel('Cosine similarity'); axes[1].legend()\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'cosine_similarity.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 5. Recall@K ──────────────────────────────────────────────────────────
    cells.append(md("## 5 — Recall@K on the full dataset"))

    cells.append(code(
        "def recall_at_k(V: np.ndarray, T: np.ndarray, ks=(1, 5, 10)):\n"
        "    \"\"\"V, T: L2-normalised (N, D). Returns R@K for each k.\"\"\"\n"
        "    N = len(V)\n"
        "    # Compute in chunks to avoid N*N full matrix for large N\n"
        "    CHUNK = 2048\n"
        "    hits = {k: 0 for k in ks}\n"
        "    labels = np.arange(N)\n"
        "    for s in range(0, N, CHUNK):\n"
        "        e = min(s + CHUNK, N)\n"
        "        sim = V[s:e] @ T.T          # (chunk, N)\n"
        "        for k in ks:\n"
        "            top_k = np.argpartition(-sim, min(k, N-1), axis=1)[:, :k]\n"
        "            for i_local, true_idx in enumerate(range(s, e)):\n"
        "                if true_idx in top_k[i_local]:\n"
        "                    hits[k] += 1\n"
        "    return {f'R@{k}': hits[k] / N for k in ks}\n"
        "\n"
        "print('Computing Recall@K on full dataset...')\n"
        "recalls = recall_at_k(voice_proj_embs, traj_proj_embs, ks=[1, 5, 10])\n"
        "for key, val in recalls.items():\n"
        "    baseline = float(key.split('@')[1]) / N\n"
        "    print(f'  {key}: {val*100:.2f}%  (random baseline: {baseline*100:.4f}%  |  gain: {val/baseline:.0f}x)')\n"
    ))

    cells.append(code(
        "# Per-tower Recall@1\n"
        "print('\\nRecall@1 per tower:')\n"
        "print(f'{\"Tower\":<35} {\"N\":>7} {\"R@1\":>8} {\"R@5\":>8} {\"R@10\":>8}')\n"
        "print('-' * 65)\n"
        "for tower in Cfg.TOWERS:\n"
        "    mask = tower_labels == tower\n"
        "    if mask.sum() < 10:\n"
        "        continue\n"
        "    idx = np.where(mask)[0]\n"
        "    V_t = voice_proj_embs[idx]\n"
        "    T_t = traj_proj_embs[idx]\n"
        "    r = recall_at_k(V_t, T_t, ks=[1, 5, 10])\n"
        "    n = len(idx)\n"
        "    print(f'{tower:<35} {n:>7,} {r[\"R@1\"]*100:>8.2f}% {r[\"R@5\"]*100:>8.2f}% {r[\"R@10\"]*100:>8.2f}%')\n"
    ))

    # ── 6. UMAP voice only ───────────────────────────────────────────────────
    cells.append(md("## 6 — UMAP of voice projections (2048D → 2D)"))

    cells.append(code(
        "UMAP_VOICE_FILE = RESULTS_DIR / 'umap_voice_proj.npz'\n"
        "\n"
        "if UMAP_VOICE_FILE.exists():\n"
        "    coords_voice = np.load(UMAP_VOICE_FILE)['coords']\n"
        "    print('Loaded cached voice UMAP.')\n"
        "else:\n"
        "    print('Computing voice UMAP...')\n"
        "    coords_voice = umap.UMAP(\n"
        "        n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42, verbose=True\n"
        "    ).fit_transform(voice_proj_embs).astype(np.float32)\n"
        "    np.savez(UMAP_VOICE_FILE, coords=coords_voice)\n"
        "\n"
        "fig, ax = plt.subplots(figsize=(13, 8))\n"
        "ax.scatter(coords_voice[:, 0], coords_voice[:, 1],\n"
        "           c=[TOWER_COLOR[t] for t in tower_labels],\n"
        "           s=4, alpha=0.6, linewidths=0)\n"
        "patches = [mpatches.Patch(color=TOWER_COLOR[t], label=t) for t in Cfg.TOWERS\n"
        "           if t in tower_labels]\n"
        "ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)\n"
        "ax.set_title('Joint space — voice projections UMAP (by tower)')\n"
        "ax.set_xlabel('UMAP-1'); ax.set_ylabel('UMAP-2')\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'umap_voice_proj_by_tower.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 7. UMAP traj only ────────────────────────────────────────────────────
    cells.append(md("## 7 — UMAP of trajectory projections (2048D → 2D)"))

    cells.append(code(
        "UMAP_TRAJ_FILE = RESULTS_DIR / 'umap_traj_proj.npz'\n"
        "\n"
        "if UMAP_TRAJ_FILE.exists():\n"
        "    coords_traj = np.load(UMAP_TRAJ_FILE)['coords']\n"
        "    print('Loaded cached traj UMAP.')\n"
        "else:\n"
        "    print('Computing traj UMAP...')\n"
        "    coords_traj = umap.UMAP(\n"
        "        n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42, verbose=True\n"
        "    ).fit_transform(traj_proj_embs).astype(np.float32)\n"
        "    np.savez(UMAP_TRAJ_FILE, coords=coords_traj)\n"
        "\n"
        "fig, ax = plt.subplots(figsize=(13, 8))\n"
        "ax.scatter(coords_traj[:, 0], coords_traj[:, 1],\n"
        "           c=[TOWER_COLOR[t] for t in tower_labels],\n"
        "           s=4, alpha=0.6, linewidths=0)\n"
        "patches = [mpatches.Patch(color=TOWER_COLOR[t], label=t) for t in Cfg.TOWERS\n"
        "           if t in tower_labels]\n"
        "ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)\n"
        "ax.set_title('Joint space — trajectory projections UMAP (by tower)')\n"
        "ax.set_xlabel('UMAP-1'); ax.set_ylabel('UMAP-2')\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'umap_traj_proj_by_tower.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 8. Combined UMAP ─────────────────────────────────────────────────────
    cells.append(md(
        "## 8 — Combined UMAP (voice + traj together)\n"
        "All 2×N points projected into the same 2D space. "
        "Voice points = circles, trajectory points = triangles. "
        "Paired points share the same color. "
        "A subsample of pairs is connected by lines."
    ))

    cells.append(code(
        "UMAP_COMBINED_FILE = RESULTS_DIR / 'umap_combined.npz'\n"
        "\n"
        "# Stack all embeddings: first N = voice, next N = traj\n"
        "combined = np.concatenate([voice_proj_embs, traj_proj_embs], axis=0)  # (2N, 2048)\n"
        "\n"
        "if UMAP_COMBINED_FILE.exists():\n"
        "    coords_combined = np.load(UMAP_COMBINED_FILE)['coords']\n"
        "    print('Loaded cached combined UMAP.')\n"
        "else:\n"
        "    print('Computing combined UMAP (2N points)...')\n"
        "    coords_combined = umap.UMAP(\n"
        "        n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42, verbose=True\n"
        "    ).fit_transform(combined).astype(np.float32)\n"
        "    np.savez(UMAP_COMBINED_FILE, coords=coords_combined)\n"
        "\n"
        "cv = coords_combined[:N]   # voice\n"
        "ct = coords_combined[N:]   # traj\n"
        "print(f'Combined coords shape: {coords_combined.shape}')\n"
    ))

    cells.append(code(
        "# ── Plot 1: colored by modality ──────────────────────────────────────────\n"
        "fig, ax = plt.subplots(figsize=(13, 9))\n"
        "ax.scatter(cv[:, 0], cv[:, 1], c='tomato',    s=3, alpha=0.4,\n"
        "           linewidths=0, label=f'Voice ({N:,})')\n"
        "ax.scatter(ct[:, 0], ct[:, 1], c='steelblue', s=3, alpha=0.4,\n"
        "           linewidths=0, label=f'Trajectory ({N:,})')\n"
        "\n"
        "# Draw lines for a subsample of paired points\n"
        "N_LINES = 500\n"
        "rng = np.random.default_rng(0)\n"
        "idx_lines = rng.choice(N, N_LINES, replace=False)\n"
        "for i in idx_lines:\n"
        "    ax.plot([cv[i,0], ct[i,0]], [cv[i,1], ct[i,1]],\n"
        "            color='grey', alpha=0.15, lw=0.5)\n"
        "\n"
        "ax.legend(fontsize=10, markerscale=3)\n"
        "ax.set_title(f'Combined UMAP — voice vs trajectory ({N_LINES} pairs connected)')\n"
        "ax.set_xlabel('UMAP-1'); ax.set_ylabel('UMAP-2')\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'umap_combined_modality.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    cells.append(code(
        "# ── Plot 2: combined, colored by tower ───────────────────────────────────\n"
        "fig, axes = plt.subplots(1, 2, figsize=(22, 9))\n"
        "\n"
        "for ax, (points, title) in zip(axes, [\n"
        "    (cv, 'Voice projections'),\n"
        "    (ct, 'Traj  projections'),\n"
        "]):\n"
        "    ax.scatter(points[:, 0], points[:, 1],\n"
        "               c=[TOWER_COLOR[t] for t in tower_labels],\n"
        "               s=4, alpha=0.5, linewidths=0)\n"
        "    patches = [mpatches.Patch(color=TOWER_COLOR[t], label=t)\n"
        "               for t in Cfg.TOWERS if t in tower_labels]\n"
        "    ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=7)\n"
        "    ax.set_title(f'Combined UMAP — {title} by tower')\n"
        "    ax.set_xlabel('UMAP-1'); ax.set_ylabel('UMAP-2')\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'umap_combined_by_tower.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 9. Pair distance analysis ─────────────────────────────────────────────
    cells.append(md("## 9 — Pair distance in UMAP space"))

    cells.append(code(
        "# Euclidean distance in 2D combined UMAP between each voice-traj pair\n"
        "pair_dist_2d = np.linalg.norm(cv - ct, axis=1)   # (N,)\n"
        "\n"
        "print('Euclidean distance in 2D UMAP between paired voice & traj points:')\n"
        "print(f'  mean  = {pair_dist_2d.mean():.4f}')\n"
        "print(f'  std   = {pair_dist_2d.std():.4f}')\n"
        "print(f'  p5    = {np.percentile(pair_dist_2d,  5):.4f}')\n"
        "print(f'  p50   = {np.percentile(pair_dist_2d, 50):.4f}')\n"
        "print(f'  p95   = {np.percentile(pair_dist_2d, 95):.4f}')\n"
        "\n"
        "# Cosine distance in 2048D joint space\n"
        "cos_dist_2048 = 1 - pos_sim  # (N,)  already computed above\n"
        "\n"
        "fig, axes = plt.subplots(1, 2, figsize=(16, 6))\n"
        "\n"
        "axes[0].hist(pair_dist_2d, bins=80, color='steelblue', edgecolor='none')\n"
        "axes[0].set_title('Euclidean distance of paired points (2D UMAP)')\n"
        "axes[0].set_xlabel('L2 distance'); axes[0].set_ylabel('N pairs')\n"
        "axes[0].axvline(pair_dist_2d.mean(), color='red', ls='--', lw=1.5,\n"
        "                label=f'mean={pair_dist_2d.mean():.3f}')\n"
        "axes[0].legend()\n"
        "\n"
        "axes[1].hist(cos_dist_2048, bins=80, color='tomato', edgecolor='none')\n"
        "axes[1].set_title('Cosine distance of paired points (2048D joint space)')\n"
        "axes[1].set_xlabel('Cosine distance'); axes[1].set_ylabel('N pairs')\n"
        "axes[1].axvline(cos_dist_2048.mean(), color='navy', ls='--', lw=1.5,\n"
        "                label=f'mean={cos_dist_2048.mean():.3f}')\n"
        "axes[1].legend()\n"
        "\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'pair_distances.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    cells.append(code(
        "# Scatter: 2D UMAP distance vs cosine distance in 2048D\n"
        "fig, ax = plt.subplots(figsize=(9, 7))\n"
        "sc = ax.scatter(cos_dist_2048, pair_dist_2d,\n"
        "                c=[TOWER_COLOR[t] for t in tower_labels],\n"
        "                s=3, alpha=0.4, linewidths=0)\n"
        "from scipy.stats import spearmanr\n"
        "rho, pval = spearmanr(cos_dist_2048, pair_dist_2d)\n"
        "ax.set_xlabel('Cosine distance in 2048D joint space')\n"
        "ax.set_ylabel('L2 distance in 2D UMAP')\n"
        "ax.set_title(f'Distance correlation  (Spearman ρ={rho:.3f}, p={pval:.1e})')\n"
        "patches = [mpatches.Patch(color=TOWER_COLOR[t], label=t)\n"
        "           for t in Cfg.TOWERS if t in tower_labels]\n"
        "ax.legend(handles=patches, bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=7)\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'distance_correlation.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 10. Per-tower metrics summary ─────────────────────────────────────────
    cells.append(md("## 10 — Per-tower alignment summary"))

    cells.append(code(
        "import pandas as pd\n"
        "\n"
        "rows = []\n"
        "for tower in Cfg.TOWERS:\n"
        "    mask = tower_labels == tower\n"
        "    n = mask.sum()\n"
        "    if n < 10:\n"
        "        continue\n"
        "    ps  = pos_sim[mask]\n"
        "    pd2 = pair_dist_2d[mask]\n"
        "    V_t = voice_proj_embs[mask]\n"
        "    T_t = traj_proj_embs[mask]\n"
        "    r   = recall_at_k(V_t, T_t, ks=[1, 5, 10])\n"
        "    rows.append({\n"
        "        'tower':        tower,\n"
        "        'N':            n,\n"
        "        'cos_sim_mean': ps.mean(),\n"
        "        'cos_sim_std':  ps.std(),\n"
        "        'umap_dist':    pd2.mean(),\n"
        "        'R@1':          r['R@1'],\n"
        "        'R@5':          r['R@5'],\n"
        "        'R@10':         r['R@10'],\n"
        "    })\n"
        "\n"
        "df_metrics = pd.DataFrame(rows).set_index('tower')\n"
        "print(df_metrics.round(4).to_string())\n"
        "\n"
        "df_metrics[['R@1','R@5','R@10']].plot(\n"
        "    kind='bar', figsize=(14, 6),\n"
        "    color=['#e63946','#457b9d','#2a9d8f'], edgecolor='none',\n"
        ")\n"
        "plt.title('Recall@K per tower')\n"
        "plt.ylabel('Recall'); plt.xticks(rotation=30, ha='right', fontsize=8)\n"
        "plt.tight_layout()\n"
        "plt.savefig(RESULTS_DIR / 'recall_per_tower.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()\n"
    ))

    # ── 11. Interactive Plotly ────────────────────────────────────────────────
    cells.append(md("## 11 — Interactive combined UMAP (Plotly)"))

    cells.append(code(
        "transcriptions = [m.get('transcription_text', '') for m in meta_list]\n"
        "\n"
        "traces = []\n"
        "for tower in Cfg.TOWERS:\n"
        "    mask = tower_labels == tower\n"
        "    if not mask.any():\n"
        "        continue\n"
        "    idx_t = np.where(mask)[0]\n"
        "\n"
        "    hover_v = [\n"
        "        (f'<b>[VOICE]</b> {tower}<br>'\n"
        "         f'<b>cos_sim:</b> {pos_sim[i]:.3f}<br>'\n"
        "         f'<b>Transcript:</b> {transcriptions[i][:120]}')\n"
        "        for i in idx_t\n"
        "    ]\n"
        "    hover_t = [\n"
        "        (f'<b>[TRAJ]</b> {tower}<br>'\n"
        "         f'<b>cos_sim:</b> {pos_sim[i]:.3f}<br>'\n"
        "         f'<b>Callsign:</b> {meta_list[i].get(\"callsign\",\"\")}')\n"
        "        for i in idx_t\n"
        "    ]\n"
        "\n"
        "    traces.append(go.Scatter(\n"
        "        x=cv[mask, 0], y=cv[mask, 1], mode='markers',\n"
        "        name=f'{tower} voice',\n"
        "        marker=dict(size=5, color=TOWER_COLOR[tower], opacity=0.6,\n"
        "                    symbol='circle'),\n"
        "        text=hover_v, hovertemplate='%{text}<extra></extra>',\n"
        "        legendgroup=tower,\n"
        "    ))\n"
        "    traces.append(go.Scatter(\n"
        "        x=ct[mask, 0], y=ct[mask, 1], mode='markers',\n"
        "        name=f'{tower} traj',\n"
        "        marker=dict(size=5, color=TOWER_COLOR[tower], opacity=0.6,\n"
        "                    symbol='triangle-up'),\n"
        "        text=hover_t, hovertemplate='%{text}<extra></extra>',\n"
        "        legendgroup=tower, showlegend=False,\n"
        "    ))\n"
        "\n"
        "fig_plotly = go.Figure(traces)\n"
        "fig_plotly.update_layout(\n"
        "    title='Combined UMAP — circles=voice, triangles=traj (hover for metadata)',\n"
        "    xaxis_title='UMAP-1', yaxis_title='UMAP-2',\n"
        "    width=1100, height=750,\n"
        ")\n"
        "fig_plotly.show()\n"
    ))

    nb.cells = cells
    return nb


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating notebooks...")
    nb1 = make_traj_features_nb()
    nb_save(nb1, NB_DIR / "visualization_proj_traj_features.ipynb")

    nb2 = make_joint_space_nb()
    nb_save(nb2, NB_DIR / "visualization_proj_joint_space.ipynb")
    print("Done.")
