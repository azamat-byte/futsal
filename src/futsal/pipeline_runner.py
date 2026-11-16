"""End-to-end one-click futsal pipeline runner.

Executes Phases 1 -> 2 -> 3 -> 4 -> 6 -> 5 seamlessly and outputs a single final broadcast video:
`broadcast_tactical.mp4` with 2D radar, Voronoi control, ball possession trails, and jersey IDs.
Supports both hosted Roboflow inference (when ROBOFLOW_API_KEY is set) and local YOLO weights
(`best.pt`, `keypointsbest.pt`, `yolo11n-pose.pt`).
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import shutil

import cv2
import pandas as pd

from futsal.match.pose import AnklePoseEstimator, NoPoseEstimator
from futsal.phase1.config import Phase1Config
from futsal.phase1.detection import LocalYoloDetector, RoboflowDetector
from futsal.phase1.pipeline import Phase1Pipeline
from futsal.phase1.video import VideoReader
from futsal.phase2.pipeline import Phase2Pipeline
from futsal.phase3.pipeline import Phase3Pipeline
from futsal.phase4.cli import LocalYoloBallDetector
from futsal.phase4.pipeline import Phase4Pipeline
from futsal.phase5.pipeline import Phase5Pipeline
from futsal.player_id_ocr import VLMJerseyOCR
from futsal.reid_boundary import InPlayBoundaryFilter, PlayerIdentityManager
from futsal.roboflow_keypoints import RoboflowKeypointModel

LOG = logging.getLogger("futsal.pipeline_runner")


def run_full_pipeline(
    video_path: Path,
    output_dir: Path,
    max_frames: int | None = None,
    stride_keypoints: int = 30,
    api_key: str | None = None,
    clean_intermediates: bool = False,
    device: str | int | None = None,
    skip_vlm_ocr: bool = False,
) -> Path:
    """Run all phases end-to-end and return the path to the final video."""
    import torch
    from dotenv import load_dotenv

    load_dotenv()

    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    api_key = (api_key or os.environ.get("ROBOFLOW_API_KEY", "")).strip()
    local_det_weights = Path("best.pt")
    local_kp_weights = Path("keypointsbest.pt")
    local_pose_weights = Path("yolo11n-pose.pt")

    if not api_key and not (local_det_weights.is_file() and local_kp_weights.is_file()):
        raise ValueError(
            "Provide ROBOFLOW_API_KEY or place local weights (best.pt and keypointsbest.pt) in the working directory."
        )

    p1_dir = output_dir / "p1"
    p2_dir = output_dir / "p2"
    p3_dir = output_dir / "p3"
    p4_dir = output_dir / "p4"
    p5_dir = output_dir / "p5"

    with VideoReader(video_path) as reader:
        assert reader.info is not None
        total_frames = reader.info.frame_count
        fps = reader.info.fps

    frames_to_process = min(total_frames, max_frames) if max_frames else total_frames
    LOG.info(f"Starting 1-click pipeline for {frames_to_process} frames ({frames_to_process / fps:.1f}s) @ {fps} fps")

    # --- Phase 1: Player Detection + ByteTrack + Team Clustering ---
    if not (p1_dir / "tracks.csv").is_file():
        LOG.info("=== Phase 1: Player Detection & Tracking ===")
        shutil.rmtree(p1_dir, ignore_errors=True)
        p1_config = Phase1Config()
        if local_det_weights.is_file() and not api_key:
            detector = LocalYoloDetector(local_det_weights, config=p1_config.detector, device=resolved_device)
        else:
            detector = RoboflowDetector(config=p1_config.detector, api_key=api_key)
        try:
            Phase1Pipeline(detector, p1_config).run(
                video=video_path,
                output=p1_dir,
                max_frames=frames_to_process,
            )
        finally:
            detector.close()

    # --- Phase 2: Keypoints Calibration + 2D Radar Projection ---
    cal_file = output_dir / "calibration.json"
    if not cal_file.is_file():
        LOG.info("=== Phase 2: Court Auto-Calibration ===")
        kp_model = RoboflowKeypointModel(
            api_key=api_key,
            keypoint_threshold=0.35,
            weights_path=local_kp_weights if (local_kp_weights.is_file() and not api_key) else None,
            device=resolved_device,
        )
        try:
            kp_model.auto_calibrate_video(
                video=video_path,
                output=cal_file,
                start_frame=0,
                max_frames=frames_to_process,
                stride=stride_keypoints,
            )
        finally:
            kp_model.close()

    if not (p2_dir / "positions.csv").is_file():
        LOG.info("=== Phase 2: 2D Pitch Projection ===")
        shutil.rmtree(p2_dir, ignore_errors=True)
        Phase2Pipeline().run(
            phase1=p1_dir,
            calibration_path=cal_file,
            output=p2_dir,
            video_override=video_path,
        )

    # --- Phase 3: Physical (Speed/Distance) & Spatial (Voronoi) ---
    if not (p3_dir / "metrics.csv").is_file():
        LOG.info("=== Phase 3: Speed, Distance & Pitch Control ===")
        shutil.rmtree(p3_dir, ignore_errors=True)
        Phase3Pipeline().run(
            phase2=p2_dir,
            output=p3_dir,
            video_override=video_path,
        )

    # --- Phase 4: Ball Detection, Ankle Pose & Possession Engine ---
    if not (p4_dir / "possession_tracks.csv").is_file():
        LOG.info("=== Phase 4: Ball, Pose & Possession Analysis ===")
        shutil.rmtree(p4_dir, ignore_errors=True)
        p1_config = Phase1Config()
        if local_det_weights.is_file() and not api_key:
            ball_det = LocalYoloBallDetector(local_det_weights, device=resolved_device)
        else:
            ball_det = RoboflowDetector(config=p1_config.detector, api_key=api_key)

        if local_pose_weights.is_file():
            pose_est = AnklePoseEstimator(local_pose_weights, device=resolved_device)
        elif api_key:
            pose_est = RoboflowKeypointModel(api_key=api_key)
        else:
            pose_est = NoPoseEstimator()

        try:
            Phase4Pipeline(detector=ball_det, pose_estimator=pose_est, confirm_s=0.06).run(
                phase2=p2_dir,
                output=p4_dir,
                phase3=p3_dir,
                video_override=video_path,
            )
        finally:
            ball_det.close()
            if hasattr(pose_est, "close"):
                pose_est.close()

    # --- Phase 6: VLM Jersey Number OCR + Boundary Filter + Stitched IDs ---
    LOG.info("=== Phase 6: VLM Jersey Number OCR & Re-ID ===")
    tracks_csv = p4_dir / "possession_tracks.csv"
    tracks_df = pd.read_csv(tracks_csv)
    if "is_active" not in tracks_df.columns:
        ocr = None
        if not skip_vlm_ocr:
            try:
                vlm_device = "cuda" if torch.cuda.is_available() else "cpu"
                ocr = VLMJerseyOCR(model_id="HuggingFaceTB/SmolVLM-256M-Instruct", device=vlm_device)
            except Exception as exc:
                LOG.warning("VLM OCR unavailable (%s); continuing with visual Re-ID memory bank only", exc)
                ocr = None
        mgr = PlayerIdentityManager(ocr=ocr, entry_ocr_frames=3, max_ocr_attempts=8)
        bfilter = InPlayBoundaryFilter()

        by_frame = {int(f): g.to_dict("records") for f, g in tracks_df.groupby("frame_index")}
        enriched_rows = []
        cap = cv2.VideoCapture(str(video_path))
        for i in range(frames_to_process):
            ok, frame = cap.read()
            if not ok:
                break
            rows = by_frame.get(i)
            if not rows:
                continue
            rows = bfilter.filter_frame_rows(rows)
            enriched_rows.extend(mgr.update_frame(frame, rows, frame_index=i))
            if i % 600 == 0:
                LOG.info(f"Re-ID progress: {i}/{frames_to_process} frames")
        cap.release()
        if enriched_rows:
            pd.DataFrame(enriched_rows).to_csv(tracks_csv, index=False)

    # --- Phase 5: Broadcast Compositing + Final Output Video ---
    final_video = output_dir / "broadcast_tactical.mp4"
    LOG.info("=== Phase 5: Rendering Final Broadcast Tactical Video ===")
    shutil.rmtree(p5_dir, ignore_errors=True)
    Phase5Pipeline().run(
        phase2=p2_dir,
        output=p5_dir,
        phase3=p3_dir,
        phase4=p4_dir,
        video_override=video_path,
    )

    # Copy the final video and full dashboard bundle directly to the output directory root
    for bundle_name in (
        "broadcast_tactical.mp4",
        "telemetry.db",
        "match_report.json",
        "player_summary.csv",
        "events.csv",
        "dashboard_tracks.csv",
        "heatmaps.npz",
        "run.json",
    ):
        src_file = p5_dir / bundle_name
        if src_file.is_file():
            shutil.copy2(src_file, output_dir / bundle_name)

    LOG.info(f"SUCCESS: Final product video saved to: {final_video}")

    if clean_intermediates:
        LOG.info("Cleaning up intermediate phase directories...")
        for d in (p1_dir, p2_dir, p3_dir, p4_dir, p5_dir):
            shutil.rmtree(d, ignore_errors=True)

    return final_video


def main():
    parser = argparse.ArgumentParser(description="One-Click Futsal Match Analysis Pipeline")
    parser.add_argument("--video", type=Path, required=True, help="Input match video (e.g. 9-min clip)")
    parser.add_argument("--output", type=Path, default=Path("runs/match_output"), help="Output directory")
    parser.add_argument("--max-frames", type=int, default=None, help="Process up to N frames")
    parser.add_argument("--stride-keypoints", type=int, default=30, help="Stride for court keypoints")
    parser.add_argument("--device", default=None, help="Inference device (e.g. 0 or cpu)")
    parser.add_argument("--skip-vlm-ocr", action="store_true", help="Skip HuggingFace SmolVLM OCR download/inference")
    parser.add_argument("--clean", action="store_true", help="Remove intermediate files after completion")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = run_full_pipeline(
        video_path=args.video,
        output_dir=args.output,
        max_frames=args.max_frames,
        stride_keypoints=args.stride_keypoints,
        clean_intermediates=args.clean,
        device=args.device,
        skip_vlm_ocr=args.skip_vlm_ocr,
    )
    print(f"\nFinal Video Generated: {out}")


if __name__ == "__main__":
    main()
