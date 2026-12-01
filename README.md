# Futsal AI Tactical Analysis

A unified, GPU-ready futsal tactical analysis pipeline powered by your fine-tuned **Roboflow RF-DETR** models and **Google Colab**:

- **Player / Goalkeeper / Referee / Ball / Jersey Number Detection**: `abc-dctfs/new_futsal-z76hb-1-rfdetr-small-t1`
- **26-Point Futsal Court Keypoints**: `s-workspace-bimfr/keypoints-ovj9c-11-rfdetr-keypoint-two-stage-t1`

## Quick Start (Google Colab — Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/azamat-byte/futsal/blob/main/notebooks/futsal_colab.ipynb)

1. Open [notebooks/futsal_colab.ipynb](notebooks/futsal_colab.ipynb) in Google Colab (via the badge above or `File -> Upload notebook`).
2. Select a GPU runtime (`Runtime -> Change runtime type -> T4 GPU`).
3. In Colab's left sidebar **Secrets** panel, add `ROBOFLOW_API_KEY` (for `abc-dctfs`) and `ROBOFLOW_KEYPOINT_API_KEY` (for `s-workspace-bimfr`), and toggle **Notebook access** on.
4. Set `INPUT_VIDEO` / `OUTPUT_DIR` on Google Drive (or set `USE_GOOGLE_DRIVE = False` to upload a clip directly) and run all cells.

## What It Produces

| Deliverable | Description |
|---|---|
| `broadcast_tactical.mp4` | H.264 broadcast video with source audio, player ellipses, jersey IDs, ball trail, possession indicator, live HUD, and inset 2D radar |
| `radar.mp4` | Synchronized standalone H.264 40×20 m 2D tactical radar with Voronoi pitch control, team convex hulls, and ball |
| `charts/team_heatmaps.png` | Smoothed 2D court occupancy heatmaps for Team A and Team B |
| `charts/pass_shot_map.png` | Directed pass network & shot map plotted on the FIFA 40×20 m futsal court |
| `charts/tactical_timeline.png` | Voronoi pitch control % and team convex-hull compactness over match time |
| `charts/player_physical.png` | Top active players by distance covered, average speed, and top sprint speed |
| `telemetry.db` | SQLite WAL database (`player_telemetry` & `match_events`) supporting persistent jersey-number aggregation |
| `match_report.json` | Match-level possession %, pitch control %, distance covered, pass/shot counts, and stitched player summaries |
| `events.csv`, `player_summary.csv`, `dashboard_tracks.csv`, `tactical_timeline.csv`, `heatmaps.npz` | Full per-frame & aggregated telemetry exports |

## Run from CLI (Local Python / GPU)

Install the package:

```bash
pip install -e .
# On GPU / Colab (adds Roboflow GPU Inference SDK + 4-bit Qwen2.5-VL / SmolVLM OCR + SigLIP Re-ID):
pip install -e ".[colab]"
```

Set `ROBOFLOW_API_KEY` (and `ROBOFLOW_KEYPOINT_API_KEY` if your keypoint model is in a separate workspace) in your environment or `.env`, then run the unified pipeline:

```bash
python -m futsal --video match.mp4 --output runs/match_01 --max-frames 3600 --stride-keypoints 15
```

Or run individual stages via `python -m futsal.phase1`, `futsal.phase2`, `futsal.phase3`, `futsal.phase4`, `futsal.phase5`.

## Pipeline Architecture

| Stage | Module | Role |
|---|---|---|
| Phase 1 | `src/futsal/phase1/` | Single-pass RF-DETR person + ball + jersey-number detection (`tracks.csv`, cached `balls.csv` & `numbers.csv`), ByteTrack, court-agnostic jersey color clustering |
| Phase 2 | `src/futsal/roboflow_keypoints.py`, `src/futsal/phase2/` | Cut-aware 26-keypoint automatic homography calibration, white-line refinement, optical-flow bridging, 40×20 m projection |
| Phase 3 | `src/futsal/phase3/`, `src/futsal/match/spatial.py` | Median-smoothed player speed/distance (physically bounded to futsal sprints), Voronoi pitch control, team convex hulls |
| Phase 4 | `src/futsal/phase4/`, `src/futsal/match/events.py` | Zero-re-inference cached ball selection with short-gap interpolation, foot-anchor possession engine, pass & shot event detection |
| Phase 6 | `src/futsal/player_id_ocr.py`, `src/futsal/reid_boundary.py` | Two-stage RF-DETR number + 4-bit Qwen2.5-VL / SmolVLM jersey OCR, SigLIP visual Re-ID stitching across cuts/substitutions, FIFA touchline/bench boundary filtering |
| Phase 5 | `src/futsal/phase5/`, `src/futsal/telemetry_sqlite.py`, `src/futsal/visuals.py` | Broadcast + standalone radar H.264 compositing, SQLite WAL telemetry streaming, shot-to-goal confirmation, and tactical PNG charts |

## Tests

```bash
pytest -q
```
