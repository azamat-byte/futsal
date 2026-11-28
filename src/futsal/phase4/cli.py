"""Phase 4 CLI: Ball Possession & Event Engine (reuses Phase 1 cached balls when available)."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from futsal.match.pose import AnklePoseEstimator, FootAnchorEstimator, NoPoseEstimator
from futsal.phase1.config import Phase1Config
from futsal.phase1.detection import RoboflowDetector
from .pipeline import CachedBallDetector, Phase4Pipeline


def _resolve_cached_balls(phase2_run: Path, balls_csv: Path | None = None) -> Path | None:
    if balls_csv is not None and balls_csv.is_file():
        return balls_csv
    manifest_path = phase2_run / "run.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        p1_str = manifest.get("phase1_run")
        if p1_str:
            cand = Path(p1_str) / "balls.csv"
            if cand.is_file():
                return cand
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 4: Ball Possession & Pass/Shot Event Detection"
    )
    parser.add_argument("--phase2-run", type=Path, required=True, help="Completed Phase 2 run directory")
    parser.add_argument("--phase3-run", type=Path, help="Optional completed Phase 3 run directory for speeds")
    parser.add_argument("--output", type=Path, required=True, help="New output directory for Phase 4")
    parser.add_argument("--config", type=Path, help="Phase 1 JSON config for fallback ball detector")
    parser.add_argument("--balls-csv", type=Path, help="Optional cached Phase 1 balls.csv (auto-detected)")
    parser.add_argument("--pose-weights", type=Path, help="Optional local COCO human pose checkpoint (e.g. yolo11n-pose.pt)")
    parser.add_argument("--device", default="cpu", help="Device for optional pose inference (e.g. cpu or 0)")
    parser.add_argument("--confirm-seconds", type=float, default=0.06, help="Temporal smoothing dwell time (s)")
    parser.add_argument("--no-pose", action="store_true", help="Disable foot/pose anchors completely")
    parser.add_argument("--no-video", action="store_true", help="Skip intermediate tactical_events.mp4 encoding")
    parser.add_argument("--video", type=Path, help="Optional relocated source video")
    args = parser.parse_args(argv)
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    detector = None
    pose = None
    try:
        cached = _resolve_cached_balls(args.phase2_run, args.balls_csv)
        if cached is not None:
            logging.info("Reusing Phase 1 cached ball detections from %s (zero re-inference)", cached)
            detector = CachedBallDetector(cached)
        else:
            api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
            cfg = Phase1Config.load(args.config)
            detector = RoboflowDetector(cfg.detector, api_key)

        if args.no_pose:
            pose = NoPoseEstimator()
        elif args.pose_weights is not None:
            pose = AnklePoseEstimator(args.pose_weights, device=args.device)
        else:
            pose = FootAnchorEstimator()

        output = Phase4Pipeline(detector, pose, confirm_s=args.confirm_seconds).run(
            args.phase2_run,
            args.output,
            args.phase3_run,
            args.video,
            render_video=not args.no_video,
        )
        logging.info("Completed Phase 4: %s", output)
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        logging.error("%s", error)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if detector is not None:
            detector.close()
        if hasattr(pose, "close"):
            pose.close()


if __name__ == "__main__":
    raise SystemExit(main())
