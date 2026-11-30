"""Unified end-to-end Futsal AI Tactical Analysis pipeline runner.

Executes Phases 1 -> 2 -> 3 -> 4 -> 6 (Re-ID & OCR) -> 5 (Broadcast + Radar + Charts)
using your fine-tuned Roboflow RF-DETR detection & 26-keypoint court models:
- Detection : abc-dctfs/new_futsal-z76hb-1-rfdetr-small-t1 (players, GKs, ball & jersey numbers)
- Keypoints : s-workspace-bimfr/keypoints-ovj9c-11-rfdetr-keypoint-two-stage-t1

Key optimizations:
- Zero duplicate detection inference (Phase 1 caches `balls.csv`, Phase 4 reuses it with gap interpolation)
- Zero bogus keypoint inference in Phase 4 (`FootAnchorEstimator` by default, optional `--pose-weights`)
- Zero redundant intermediate 1080p video encoding (`render_video=False` for Phases 1–4)
- Renders final H.264 `broadcast_tactical.mp4` + standalone `radar.mp4` + 4 tactical PNG charts
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import shutil
from typing import Mapping

import cv2
import pandas as pd

from futsal.match.pose import AnklePoseEstimator, FootAnchorEstimator
from futsal.phase1.config import DetectorConfig, Phase1Config
from futsal.phase1.detection import LocalYoloDetector, RoboflowDetector
from futsal.phase1.pipeline import Phase1Pipeline
from futsal.phase1.video import VideoReader
from futsal.phase2.pipeline import Phase2Pipeline
from futsal.phase3.pipeline import Phase3Pipeline
from futsal.phase4.pipeline import CachedBallDetector, Phase4Pipeline
from futsal.phase5.pipeline import Phase5Pipeline
from futsal.player_id_ocr import ParseqJerseyOCR, VLMJerseyOCR, load_roster_map
from futsal.reid_boundary import InPlayBoundaryFilter, SigLIPEmbedder, TrackJerseyResolver
from futsal.roboflow_keypoints import (
    DEFAULT_DETECTION_MODEL_ID,
    DEFAULT_KEYPOINT_MODEL_ID,
    RoboflowKeypointModel,
)
from futsal.visuals import generate_all_charts

LOG = logging.getLogger("futsal.pipeline_runner")


def run_full_pipeline(
    video_path: Path,
    output_dir: Path,
    max_frames: int | None = None,
    start_frame: int = 0,
    stride_keypoints: int = 15,
    api_key: str | None = None,
    detection_model_id: str = DEFAULT_DETECTION_MODEL_ID,
    keypoint_model_id: str = DEFAULT_KEYPOINT_MODEL_ID,
    roster_map: str | Path | Mapping[str, Mapping[int | str, str]] | None = None,
    team_names: Mapping[str, str] | None = None,
    clean_intermediates: bool = False,
    device: str | int | None = None,
    skip_vlm_ocr: bool = False,
    use_siglip: bool = True,
    ocr_backend: str = "vlm",
    vlm_model_id: str | None = None,
    top_k_ocr: int = 10,
    max_jersey_number: int = 99,
    force_reid: bool = False,
    gate_broadcast_scenes: bool = True,
    pose_weights: Path | None = None,
    render_intermediates: bool = False,
) -> Path:
    """Run the unified futsal tactical pipeline end-to-end and return `broadcast_tactical.mp4`."""
    from dotenv import load_dotenv

    load_dotenv()

    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False

    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = device if device is not None else (0 if has_cuda else "cpu")
    base_api_key = (api_key or os.environ.get("ROBOFLOW_API_KEY", "")).strip()
    det_api_key = (os.environ.get("ROBOFLOW_DETECTION_API_KEY", "").strip() or base_api_key)
    kp_api_key = (os.environ.get("ROBOFLOW_KEYPOINT_API_KEY", "").strip() or base_api_key)
    local_det_weights = Path("best.pt")
    local_kp_weights = Path("keypointsbest.pt")

    if not det_api_key and not (local_det_weights.is_file() and local_kp_weights.is_file()):
        raise ValueError(
            "Set ROBOFLOW_API_KEY (recommended via Colab Secrets or .env) before running the pipeline."
        )

    parsed_roster = load_roster_map(roster_map)
    p1_dir = output_dir / "p1"
    p2_dir = output_dir / "p2"
    p3_dir = output_dir / "p3"
    p4_dir = output_dir / "p4"
    p5_dir = output_dir / "p5"

    with VideoReader(video_path) as reader:
        assert reader.info is not None
        total_frames = reader.info.frame_count
        fps = reader.info.fps

    available = max(0, total_frames - start_frame)
    frames_to_process = min(available, max_frames) if max_frames else available
    if frames_to_process <= 0:
        raise ValueError(f"No frames to process (start_frame={start_frame}, total_frames={total_frames})")

    LOG.info(
        "Starting unified futsal pipeline: %d frames (%.1fs @ %.1f fps) | det=%s | kp=%s",
        frames_to_process,
        frames_to_process / fps,
        fps,
        detection_model_id,
        keypoint_model_id,
    )

    p1_config = Phase1Config(detector=DetectorConfig(model_id=detection_model_id))

    # --- Phase 1: Player + Ball + Number Detection (single pass!), ByteTrack & Team Clustering ---
    if not (p1_dir / "tracks.csv").is_file() or not (p1_dir / "balls.csv").is_file():
        LOG.info("=== Phase 1: Player, Ball & Number Detection, Tracking, Team Clustering ===")
        shutil.rmtree(p1_dir, ignore_errors=True)
        if det_api_key:
            detector = RoboflowDetector(config=p1_config.detector, api_key=det_api_key)
        else:
            detector = LocalYoloDetector(local_det_weights, config=p1_config.detector, device=resolved_device)
        try:
            Phase1Pipeline(detector, p1_config, gate_broadcast_scenes=gate_broadcast_scenes).run(
                video=video_path,
                output=p1_dir,
                start_frame=start_frame,
                max_frames=frames_to_process,
                render_video=render_intermediates,
            )
        finally:
            detector.close()

    # --- Phase 2: Cut-Aware Automatic 26-Keypoint Court Calibration + 2D Projection ---
    cal_file = output_dir / "calibration.json"
    if not cal_file.is_file():
        LOG.info("=== Phase 2a: Automatic 26-Keypoint Court Calibration (stride=%d) ===", stride_keypoints)
        kp_model = RoboflowKeypointModel(
            api_key=kp_api_key,
            model_id=keypoint_model_id,
            keypoint_threshold=0.35,
            weights_path=local_kp_weights if (not kp_api_key and local_kp_weights.is_file()) else None,
            device=resolved_device,
        )
        try:
            kp_model.auto_calibrate_video(
                video=video_path,
                output=cal_file,
                start_frame=start_frame,
                max_frames=frames_to_process,
                stride=stride_keypoints,
                scenes_path=p1_dir / "scenes.jsonl",
            )
        finally:
            kp_model.close()

    if not (p2_dir / "positions.csv").is_file():
        LOG.info("=== Phase 2b: 2D Court Homography Projection ===")
        shutil.rmtree(p2_dir, ignore_errors=True)
        Phase2Pipeline().run(
            phase1=p1_dir,
            calibration_path=cal_file,
            output=p2_dir,
            video_override=video_path,
            render_video=render_intermediates,
        )

    # --- Phase 3: Physical (Smoothed Speed/Distance) & Spatial (Voronoi/Convex Hull) ---
    if not (p3_dir / "metrics.csv").is_file():
        LOG.info("=== Phase 3: Speed, Distance & Voronoi Pitch Control ===")
        shutil.rmtree(p3_dir, ignore_errors=True)
        Phase3Pipeline().run(
            phase2=p2_dir,
            output=p3_dir,
            video_override=video_path,
            render_video=render_intermediates,
        )

    # --- Phase 4: Cached Ball Interpolation, Possession & Pass/Shot Events (Zero Re-Inference!) ---
    if not (p4_dir / "possession_tracks.csv").is_file():
        LOG.info("=== Phase 4: Cached Ball Interpolation, Possession & Pass/Shot Events ===")
        shutil.rmtree(p4_dir, ignore_errors=True)
        balls_csv = p1_dir / "balls.csv"
        if balls_csv.is_file():
            ball_det = CachedBallDetector(balls_csv)
        else:
            ball_det = RoboflowDetector(config=p1_config.detector, api_key=det_api_key)

        if pose_weights is not None and Path(pose_weights).is_file():
            pose_est = AnklePoseEstimator(pose_weights, device=resolved_device)
        else:
            pose_est = FootAnchorEstimator()

        try:
            Phase4Pipeline(detector=ball_det, pose_estimator=pose_est, confirm_s=0.06).run(
                phase2=p2_dir,
                output=p4_dir,
                phase3=p3_dir,
                video_override=video_path,
                render_video=render_intermediates,
            )
        finally:
            ball_det.close()

    # --- Phase 6: Jersey Number VLM OCR + SigLIP Re-ID Stitching + In-Play Boundary Filter ---
    LOG.info("=== Phase 6: Jersey Number OCR, Visual Re-ID & In-Play Boundary Filtering ===")
    tracks_csv = p4_dir / "possession_tracks.csv"
    tracks_df = pd.read_csv(tracks_csv)
    ocr_marker = p4_dir / ".ocr_done"
    has_any_jersey = (
        "jersey_number" in tracks_df.columns
        and pd.to_numeric(tracks_df["jersey_number"], errors="coerce").notna().any()
    )
    needs_phase6 = (
        force_reid
        or ("is_active" not in tracks_df.columns)
        or (not skip_vlm_ocr and not has_any_jersey and not ocr_marker.is_file())
    )
    if needs_phase6 and not tracks_df.empty:
        # Clear stale jersey columns when re-running Phase 6 cleanly
        for stale_col in ("jersey_number", "player_name", "profile_id", "stitched_tracker_id"):
            if stale_col in tracks_df.columns:
                tracks_df[stale_col] = None
        ocr = None
        vlm_device = "cuda" if has_cuda else "cpu"
        resolved_vlm_model = vlm_model_id
        if resolved_vlm_model is None:
            if has_cuda:
                try:
                    import bitsandbytes  # noqa: F401
                    resolved_vlm_model = "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit"
                except ImportError:
                    resolved_vlm_model = "HuggingFaceTB/SmolVLM-500M-Instruct"
            else:
                resolved_vlm_model = "HuggingFaceTB/SmolVLM-500M-Instruct"
        if not skip_vlm_ocr:
            try:
                if str(ocr_backend).lower() == "parseq":
                    ocr = ParseqJerseyOCR(device=vlm_device, max_jersey_number=max_jersey_number)
                else:
                    ocr = VLMJerseyOCR(
                        model_id=resolved_vlm_model,
                        device=vlm_device,
                        max_jersey_number=max_jersey_number,
                    )
            except Exception as exc:
                LOG.warning("Jersey OCR unavailable (%s); continuing with visual Re-ID memory bank only", exc)
                ocr = None
        embedder = SigLIPEmbedder(device=vlm_device, use_pretrained=bool(use_siglip and has_cuda))
        resolver = TrackJerseyResolver(
            ocr=ocr,
            embedder=embedder,
            roster_map=parsed_roster,
            top_k=top_k_ocr,
            max_jersey_number=max_jersey_number,
        )
        bfilter = InPlayBoundaryFilter()

        by_frame = {int(f): g.to_dict("records") for f, g in tracks_df.groupby("frame_index")}
        numbers_by_frame: dict[int, list[dict]] = {}
        numbers_csv = p1_dir / "numbers.csv"
        if numbers_csv.is_file():
            nums_df = pd.read_csv(numbers_csv)
            if not nums_df.empty:
                numbers_by_frame = {int(f): g.to_dict("records") for f, g in nums_df.groupby("frame_index")}
                LOG.info(
                    "Loaded %d Stage-1 RF-DETR jersey number detections across %d frames from numbers.csv",
                    len(nums_df),
                    len(numbers_by_frame),
                )
        enriched_rows = []
        cap = cv2.VideoCapture(str(video_path))
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        try:
            for offset in range(frames_to_process):
                f_idx = start_frame + offset
                ok, frame = cap.read()
                if not ok:
                    break
                rows = by_frame.get(f_idx)
                if not rows:
                    continue
                rows = bfilter.filter_frame_rows(rows)
                resolver.collect_frame(
                    frame,
                    rows,
                    frame_index=f_idx,
                    number_boxes=numbers_by_frame.get(f_idx),
                )
                enriched_rows.extend(rows)
        finally:
            cap.release()
        if enriched_rows:
            resolver.resolve()
            enriched_rows = resolver.apply_to_rows(enriched_rows)
            pd.DataFrame(enriched_rows).to_csv(tracks_csv, index=False)
            if ocr is not None:
                ocr_marker.write_text(
                    f"backend={ocr_backend} model={resolved_vlm_model} profiles={len(resolver.profiles)}\n",
                    encoding="utf-8",
                )
            LOG.info(
                "Phase 6 complete: assigned %d tracks across %d persistent jersey profiles",
                len(resolver.track_assignments),
                len(resolver.profiles),
            )
        # Release VLM / SigLIP GPU memory before Phase 5 rendering or subsequent pipeline runs
        del ocr, embedder, resolver
        import gc
        gc.collect()
        if has_cuda:
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    # --- Phase 5: Final H.264 Broadcast + Standalone Radar + SQLite + Tactical Charts ---
    final_video = output_dir / "broadcast_tactical.mp4"
    LOG.info("=== Phase 5: Rendering Broadcast Video, 2D Radar & SQLite Telemetry ===")
    shutil.rmtree(p5_dir, ignore_errors=True)
    Phase5Pipeline(team_names=dict(team_names) if team_names else None).run(
        phase2=p2_dir,
        output=p5_dir,
        phase3=p3_dir,
        phase4=p4_dir,
        video_override=video_path,
    )

    # Copy all final deliverables to output_dir root for easy access in Colab / Drive
    for bundle_name in (
        "broadcast_tactical.mp4",
        "radar.mp4",
        "telemetry.db",
        "match_report.json",
        "player_summary.csv",
        "events.csv",
        "dashboard_tracks.csv",
        "tactical_timeline.csv",
        "heatmaps.npz",
        "run.json",
    ):
        src_file = p5_dir / bundle_name
        if src_file.is_file():
            shutil.copy2(src_file, output_dir / bundle_name)

    cal_montage = p1_dir / "calibration.jpg"
    if cal_montage.is_file():
        shutil.copy2(cal_montage, output_dir / "team_calibration.jpg")
    scenes_jsonl = p1_dir / "scenes.jsonl"
    if scenes_jsonl.is_file():
        shutil.copy2(scenes_jsonl, output_dir / "scenes.jsonl")

    LOG.info("=== Generating Tactical Analytics Charts ===")
    generate_all_charts(output_dir, team_names=team_names)

    LOG.info("SUCCESS: Broadcast video saved to %s | Radar saved to %s", final_video, output_dir / "radar.mp4")

    if clean_intermediates:
        LOG.info("Cleaning up intermediate phase directories...")
        for d in (p1_dir, p2_dir, p3_dir, p4_dir, p5_dir):
            shutil.rmtree(d, ignore_errors=True)

    return final_video


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified Futsal AI Tactical Analysis Pipeline (Roboflow RF-DETR)")
    parser.add_argument("--video", type=Path, required=True, help="Input match video")
    parser.add_argument("--output", type=Path, default=Path("runs/match_output"), help="Output directory")
    parser.add_argument("--start-frame", type=int, default=0, help="Start frame index (default: 0)")
    parser.add_argument("--max-frames", type=int, default=None, help="Process up to N frames")
    parser.add_argument("--stride-keypoints", type=int, default=15, help="Stride for court keypoints (default: 15)")
    parser.add_argument("--detection-model", default=DEFAULT_DETECTION_MODEL_ID, help="Roboflow detection model ID")
    parser.add_argument("--keypoint-model", default=DEFAULT_KEYPOINT_MODEL_ID, help="Roboflow 26-keypoint model ID")
    parser.add_argument("--roster", type=Path, default=None, help="Optional JSON file mapping Team A/Team B jersey numbers to player names")
    parser.add_argument("--team-a-name", default=None, help="Display label for Team A (e.g. KAZ, BRA)")
    parser.add_argument("--team-b-name", default=None, help="Display label for Team B (e.g. LBY, ARG)")
    parser.add_argument("--device", default=None, help="Inference device (e.g. 0 or cpu)")
    parser.add_argument("--skip-vlm-ocr", action="store_true", help="Skip jersey number OCR")
    parser.add_argument("--ocr-backend", choices=("vlm", "parseq"), default="vlm", help="Jersey OCR backend (default: vlm)")
    parser.add_argument("--vlm-model", default=None, help="Hugging Face VLM model ID for jersey OCR (auto-selects 4-bit Qwen2.5-VL on CUDA+bnb)")
    parser.add_argument("--top-k-ocr", type=int, default=10, help="Top-K temporally spread unoccluded torso crops per track (default: 10)")
    parser.add_argument("--no-siglip", action="store_true", help="Use fast HSV visual Re-ID instead of pretrained SigLIP")
    parser.add_argument("--max-jersey-number", type=int, default=99, help="Max valid jersey number (e.g. 14 for FIFA Futsal)")
    parser.add_argument("--force-reid", action="store_true", help="Force re-running Phase 6 jersey OCR & Re-ID")
    parser.add_argument("--no-scene-gating", action="store_true", help="Disable automatic pause on close-ups, zooms, and replays")
    parser.add_argument("--pose-weights", type=Path, default=None, help="Optional local COCO human pose checkpoint")
    parser.add_argument("--render-intermediates", action="store_true", help="Also encode intermediate Phase 1-4 videos")
    parser.add_argument("--clean", action="store_true", help="Remove intermediate phase directories after completion")
    args = parser.parse_args(argv)

    cli_team_names = None
    if args.team_a_name or args.team_b_name:
        cli_team_names = {
            "team_a": args.team_a_name or "Team A",
            "team_b": args.team_b_name or "Team B",
        }

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = run_full_pipeline(
        video_path=args.video,
        output_dir=args.output,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        stride_keypoints=args.stride_keypoints,
        detection_model_id=args.detection_model,
        keypoint_model_id=args.keypoint_model,
        roster_map=args.roster,
        team_names=cli_team_names,
        clean_intermediates=args.clean,
        device=args.device,
        skip_vlm_ocr=args.skip_vlm_ocr,
        use_siglip=not args.no_siglip,
        ocr_backend=args.ocr_backend,
        vlm_model_id=args.vlm_model,
        top_k_ocr=args.top_k_ocr,
        max_jersey_number=args.max_jersey_number,
        force_reid=args.force_reid,
        gate_broadcast_scenes=not args.no_scene_gating,
        pose_weights=args.pose_weights,
        render_intermediates=args.render_intermediates,
    )
    print(f"\nFinal Broadcast Video : {out}")
    print(f"Standalone 2D Radar   : {out.parent / 'radar.mp4'}")
    print(f"Tactical Charts       : {out.parent / 'charts'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
