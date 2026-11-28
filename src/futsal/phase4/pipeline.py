"""Phase 4 Pipeline: Ball tracking, Pose-to-Ankle proximity possession, and Pass/Shot detection."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
import csv
import json
import logging
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pandas as pd
import supervision as sv

from futsal.match.events import BallSelector, EventEngine, PossessionEngine
from futsal.match.pose import FootAnchorEstimator, NoPoseEstimator
from futsal.phase1.detection import Detector
from futsal.phase1.pipeline import write_json
from futsal.phase1.video import VideoReader, VideoWriter
from futsal.phase2.geometry import project
from futsal.phase3.pipeline import PHASE3_COLUMNS, SpeedTrackingAnnotator, position_groups
from futsal.phase3.radar import SpatialRadar

LOG = logging.getLogger(__name__)
PHASE4_COLUMNS = PHASE3_COLUMNS + [
    "ball_x_px",
    "ball_y_px",
    "ball_pitch_x_m",
    "ball_pitch_y_m",
    "possession_state",
    "possession_owner_id",
    "possession_team",
    "in_possession",
]
EVENT_COLUMNS = [
    "event_id",
    "type",
    "time_s",
    "segment_id",
    "source_id",
    "receiver_id",
    "team",
    "evidence",
    "status",
    "trajectory_basis",
]


class PoseEstimator(Protocol):
    def estimate(self, frame: np.ndarray, tracks: sv.Detections) -> dict[int, list[list[float]]]:
        """Return {track_id: [[ankle_x, ankle_y], ...]} in source pixel coordinates."""
        ...


class CachedBallDetector:
    """Zero-inference ball detector backed by Phase 1's cached `balls.csv`."""

    def __init__(self, balls_csv: Path) -> None:
        self.balls_csv = Path(balls_csv)
        self._by_frame: dict[int, sv.Detections] = {}
        if self.balls_csv.is_file():
            df = pd.read_csv(self.balls_csv)
            if not df.empty and {"frame_index", "confidence", "x1", "y1", "x2", "y2"} <= set(df.columns):
                for f_idx, grp in df.groupby("frame_index"):
                    xyxy = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32)
                    conf = grp["confidence"].to_numpy(dtype=np.float32)
                    n = len(grp)
                    self._by_frame[int(f_idx)] = sv.Detections(
                        xyxy=xyxy,
                        confidence=conf,
                        class_id=np.zeros(n, dtype=int),
                        data={
                            "class_name": np.repeat("ball", n),
                            "role": np.repeat("ball", n),
                        },
                    )

    def detect_for_frame(self, frame_index: int) -> sv.Detections:
        return self._by_frame.get(int(frame_index), sv.Detections.empty())

    def detect(self, frame: np.ndarray, frame_index: int | None = None) -> sv.Detections:
        if frame_index is None:
            return sv.Detections.empty()
        return self.detect_for_frame(frame_index)

    def infer(self, frame: np.ndarray) -> dict:
        return {"predictions": []}

    def close(self) -> None:
        pass


def interpolate_ball_sequence(
    selected_by_frame: dict[int, dict | None],
    segment_by_frame: dict[int, int],
    max_gap_frames: int = 5,
    max_jump_px: float = 280.0,
) -> dict[int, dict | None]:
    """Linearly bridge short ball dropouts within the same camera segment."""
    if max_gap_frames <= 0 or not selected_by_frame:
        return selected_by_frame
    result = dict(selected_by_frame)
    present = sorted(idx for idx, val in result.items() if val is not None)
    for a, b in zip(present, present[1:]):
        gap = b - a - 1
        if not (1 <= gap <= max_gap_frames):
            continue
        if segment_by_frame.get(a) != segment_by_frame.get(b):
            continue
        ba, bb = result[a], result[b]
        assert ba is not None and bb is not None
        dist = float(np.hypot(bb["x"] - ba["x"], bb["y"] - ba["y"]))
        if dist > max_jump_px:
            continue
        box_a = np.asarray(ba["box"], dtype=float)
        box_b = np.asarray(bb["box"], dtype=float)
        for step in range(1, gap + 1):
            alpha = step / (gap + 1)
            f_idx = a + step
            if segment_by_frame.get(f_idx, segment_by_frame.get(a)) != segment_by_frame.get(a):
                break
            interp_box = (1.0 - alpha) * box_a + alpha * box_b
            result[f_idx] = {
                "x": float((1.0 - alpha) * ba["x"] + alpha * bb["x"]),
                "y": float((1.0 - alpha) * ba["y"] + alpha * bb["y"]),
                "confidence": float(0.85 * min(ba["confidence"], bb["confidence"])),
                "box": interp_box.tolist(),
                "continuous": True,
                "interpolated": True,
            }
        # Mark the right endpoint continuous too since the gap was bridged
        if result[b] is not None:
            result[b] = {**result[b], "continuous": True}
    return result


def load_homography_lookup(phase2_dir: Path) -> dict[int, np.ndarray | None]:
    """Load per-frame 3x3 image_to_pitch matrices from Phase 2 calibration_frames.jsonl."""
    lookup: dict[int, np.ndarray | None] = {}
    audit_path = phase2_dir / "calibration_frames.jsonl"
    if not audit_path.is_file():
        return lookup
    with audit_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            mat = rec.get("image_to_pitch")
            lookup[int(rec["frame_index"])] = np.asarray(mat, dtype=np.float64) if mat is not None else None
    return lookup


class PossessionAnnotator(SpeedTrackingAnnotator):
    """Draws player boxes, ankle keypoints, active possession rings, ball trail, and recent events."""

    def __init__(
        self,
        trail_length: int = 20,
        show_ankles: bool = False,
        team_names: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.ball_trail: deque[tuple[int, int]] = deque(maxlen=trail_length)
        self.recent_event: tuple[int, str] | None = None
        self.show_ankles = show_ankles
        self.team_names = {"team_a": "Team A", "team_b": "Team B", **(team_names or {})}

    def reset_trail(self) -> None:
        self.ball_trail.clear()

    def annotate_phase4(
        self,
        frame: np.ndarray,
        tracks: sv.Detections,
        rows: list[dict],
        feet: dict[int, list[list[float]]],
        ball: dict | None,
        possession: dict,
        emitted_events: list[dict],
        frame_index: int,
        segment_id: int,
    ) -> np.ndarray:
        owner_id = possession.get("owner_id")
        base_frame = frame.copy()
        if owner_id is not None:
            for row in rows:
                if int(row["track_id"]) == int(owner_id):
                    cx = round((row["x1"] + row["x2"]) / 2)
                    cy = round(row["y2"])
                    rx = max(24, round((row["x2"] - row["x1"]) * 0.65))
                    ry = max(9, round(rx * 0.35))
                    # Draw ground ring BEFORE annotate_with_metrics so LabelAnnotator draws the text pill on top
                    cv2.ellipse(base_frame, (cx, cy), (rx, ry), 0, -45, 235, (0, 255, 180), 3, cv2.LINE_AA)

        scene = self.annotate_with_metrics(
            base_frame,
            tracks,
            rows,
            frame_index,
            segment_id,
            active_owner_id=int(owner_id) if owner_id is not None else None,
            show_debug_header=False,
        )

        # 1. Draw overhead EA FC pointer triangle for the player in possession (and optional ankle debug dots)
        for row in rows:
            tid = int(row["track_id"])
            if self.show_ankles:
                for ax, ay in feet.get(tid, []):
                    pt = (round(ax), round(ay))
                    cv2.circle(scene, pt, 4, (0, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(scene, pt, 5, (20, 20, 20), 1, cv2.LINE_AA)
            if owner_id is not None and tid == int(owner_id):
                cx = round((row["x1"] + row["x2"]) / 2)
                ty = max(16, round(row["y1"]) - 8)
                tri = np.array([[cx, ty], [cx - 8, ty - 12], [cx + 8, ty - 12]], dtype=np.int32)
                cv2.fillPoly(scene, [tri], (0, 255, 180), cv2.LINE_AA)
                cv2.polylines(scene, [tri], True, (20, 20, 20), 1, cv2.LINE_AA)

        # 2. Draw ball trajectory trail and current ball marker
        if ball is not None:
            if not ball.get("continuous", False):
                self.ball_trail.clear()
            bpt = (round(ball["x"]), round(ball["y"]))
            self.ball_trail.append(bpt)
            pts = list(self.ball_trail)
            for i in range(1, len(pts)):
                thickness = max(1, round(3 * (i / len(pts))))
                cv2.line(scene, pts[i - 1], pts[i], (0, 200, 255), thickness, cv2.LINE_AA)
            cv2.circle(scene, bpt, 6, (0, 215, 255), -1, cv2.LINE_AA)
            cv2.circle(scene, bpt, 7, (15, 15, 15), 1, cv2.LINE_AA)
        else:
            self.ball_trail.clear()

        # 3. Clean Broadcast Possession & Event pill
        team_names = self.team_names
        jersey_lookup = {
            int(r["track_id"]): int(float(r["jersey_number"]))
            for r in rows
            if r.get("jersey_number") not in ("", None) and pd.notna(r.get("jersey_number"))
        }
        def _fmt_player(track_id: int) -> str:
            if track_id in jersey_lookup:
                return f"#{jersey_lookup[track_id]}"
            return f"ID{track_id}"

        if emitted_events:
            ev = emitted_events[-1]
            src_disp = _fmt_player(int(ev["source_id"]))
            tm_disp = team_names.get(str(ev["team"]), str(ev["team"]))
            ev_kind = str(ev["type"]).replace("_candidate", "").replace("_", " ").upper()
            label = f"{ev_kind}: {src_disp}"
            if ev.get("receiver_id") is not None:
                rcv_disp = _fmt_player(int(ev["receiver_id"]))
                label += f" -> {rcv_disp}"
            label += f" ({tm_disp})"
            self.recent_event = (frame_index, label)

        sh = scene.shape[0]
        if owner_id is not None:
            owner_disp = _fmt_player(int(owner_id))
            tm_disp = team_names.get(str(possession.get("team")), str(possession.get("team")))
            status_text = f"Ball Carrier: {owner_disp} ({tm_disp})"
            y0, y1 = sh - 46, sh - 16
            cv2.rectangle(scene, (14, y0), (295, y1), (20, 25, 30), -1)
            cv2.rectangle(scene, (14, y0), (295, y1), (0, 255, 180), 1, cv2.LINE_AA)
            cv2.putText(scene, status_text, (24, y1 - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 180), 1, cv2.LINE_AA)

        if self.recent_event is not None and 0 <= frame_index - self.recent_event[0] <= 45:
            y0, y1 = sh - 82, sh - 52
            cv2.rectangle(scene, (14, y0), (295, y1), (20, 75, 115), -1)
            cv2.rectangle(scene, (14, y0), (295, y1), (255, 225, 110), 1, cv2.LINE_AA)
            cv2.putText(
                scene,
                self.recent_event[1],
                (24, y1 - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 240, 150),
                1,
                cv2.LINE_AA,
            )
        return scene


class Phase4Pipeline:
    """Combines spatial tracks, ball detections, and foot/ankle keypoints to compute possession & events."""

    def __init__(
        self,
        detector: Detector,
        pose_estimator: PoseEstimator,
        confirm_s: float = 0.12,
        max_interp_frames: int = 5,
    ) -> None:
        self.detector = detector
        self.pose_estimator = pose_estimator
        self.confirm_s = confirm_s
        self.max_interp_frames = max_interp_frames

    def run(
        self,
        phase2: Path,
        output: Path,
        phase3: Path | None = None,
        video_override: Path | None = None,
        render_video: bool = True,
    ) -> Path:
        manifest = json.loads((phase2 / "run.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "completed":
            raise ValueError("Phase 4 requires a completed Phase 2 run")
        video = video_override or Path(manifest["source"])
        start = int(manifest["start_frame"])
        count = int(manifest["frames_processed"])
        length, width = manifest.get("pitch_size_m", [40.0, 20.0])
        units = manifest.get("coordinate_units", "assumed_m")

        with VideoReader(video) as reader:
            info = reader.info
            assert info is not None

        output = output.resolve()
        output.mkdir(parents=True, exist_ok=False)

        homographies = load_homography_lookup(phase2)
        csv_source = (phase3 / "metrics.csv") if (phase3 and (phase3 / "metrics.csv").is_file()) else (phase2 / "positions.csv")
        rows_by_frame: dict[int, list[dict]] = {}
        segment_by_frame: dict[int, int] = {}
        last_seg = 0
        groups = position_groups(csv_source)
        try:
            for idx, frame_rows in groups:
                if start <= idx < start + count:
                    rows_by_frame[idx] = frame_rows
                    if frame_rows:
                        last_seg = int(frame_rows[0]["segment_id"])
                    segment_by_frame[idx] = last_seg
        finally:
            groups.close()

        # Fill missing frame segment_ids forward so interpolation respects cuts
        cur_seg = 0
        for idx in range(start, start + count):
            if idx in segment_by_frame:
                cur_seg = segment_by_frame[idx]
            else:
                segment_by_frame[idx] = cur_seg

        # Pre-select and bridge short ball gaps when backed by CachedBallDetector (zero re-inference!)
        preselected_balls: dict[int, dict | None] | None = None
        if isinstance(self.detector, CachedBallDetector):
            pre_selector = BallSelector()
            raw_selected: dict[int, dict | None] = {}
            prev_seg = None
            frame_shape = (info.height, info.width, 3)
            for idx in range(start, start + count):
                seg = segment_by_frame[idx]
                if prev_seg is not None and seg != prev_seg:
                    pre_selector.reset()
                prev_seg = seg
                raw_dets = self.detector.detect_for_frame(idx)
                raw_selected[idx] = pre_selector.select(raw_dets, idx / info.fps, frame_shape)
            preselected_balls = interpolate_ball_sequence(
                raw_selected,
                segment_by_frame,
                max_gap_frames=self.max_interp_frames,
                max_jump_px=0.18 * float(np.hypot(info.width, info.height)),
            )

        ball_selector = BallSelector()
        possession_engine = PossessionEngine(confirm_s=self.confirm_s)
        event_engine = EventEngine(length=length, width=width)
        radar = SpatialRadar(length=length, width=width) if render_video else None
        annotator = PossessionAnnotator() if render_video else None

        run_meta = {
            "phase": 4,
            "status": "running",
            "phase2_run": str(phase2.resolve()),
            "phase3_run": str(phase3.resolve()) if phase3 else None,
            "source": str(video.resolve()),
            "start_frame": start,
            "frames_requested": count,
            "fps": info.fps,
            "confirm_s": self.confirm_s,
            "render_video": render_video,
            "cached_balls": isinstance(self.detector, CachedBallDetector),
        }
        write_json(output / "run.json", run_meta)

        frames_done = 0
        team_possession_counts = {"team_a": 0, "team_b": 0}
        last_segment = None
        needs_pixels = render_video or not (
            isinstance(self.detector, CachedBallDetector)
            and isinstance(self.pose_estimator, (FootAnchorEstimator, NoPoseEstimator))
        )

        try:
            with ExitStack() as stack:
                csv_file = stack.enter_context((output / "possession_tracks.csv").open("w", newline="", encoding="utf-8"))
                frame_log = stack.enter_context((output / "possession_frames.jsonl").open("w", encoding="utf-8"))
                writer = stack.enter_context(VideoWriter(output / "tactical_events.mp4", info)) if render_video else None
                if needs_pixels:
                    reader = stack.enter_context(VideoReader(video))
                    frame_iter = reader.frames(start, count)
                else:
                    # Lightweight virtual frame shape stub — avoids decoding 1080p video when unneeded
                    stub = np.broadcast_to(np.uint8(0), (info.height, info.width, 1))
                    frame_iter = ((idx, stub) for idx in range(start, start + count))

                csv_writer = csv.DictWriter(csv_file, fieldnames=PHASE4_COLUMNS, extrasaction="ignore")
                csv_writer.writeheader()

                for index, frame in frame_iter:
                    rows = rows_by_frame.get(index, [])
                    time_s = index / info.fps
                    segment = segment_by_frame.get(index, last_segment or 0)
                    if last_segment is not None and segment != last_segment:
                        ball_selector.reset()
                        possession_engine.reset()
                        event_engine.reset()
                        if annotator is not None:
                            annotator.reset_trail()
                    last_segment = segment

                    boxes = np.array([[r[k] for k in ("x1", "y1", "x2", "y2")] for r in rows]).reshape(-1, 4)
                    tracks = sv.Detections(
                        xyxy=boxes.astype(np.float32) if len(rows) else np.empty((0, 4), np.float32),
                        confidence=np.array([r["detection_confidence"] for r in rows], np.float32),
                        class_id=np.zeros(len(rows), int),
                        tracker_id=np.array([r["track_id"] for r in rows], int),
                        data={"role": np.array([r["role"] for r in rows])},
                    )

                    # 1. Estimate foot/ankle keypoints and select ball
                    feet = self.pose_estimator.estimate(frame, tracks)
                    if preselected_balls is not None:
                        ball = preselected_balls.get(index)
                    else:
                        try:
                            raw_detections = self.detector.detect(frame, rows, feet)
                        except TypeError:
                            raw_detections = self.detector.detect(frame)
                        ball = ball_selector.select(raw_detections, time_s, frame.shape)

                    # 2. Project ball center to 2D pitch if homography is valid
                    matrix = homographies.get(index)
                    ball_pitch = None
                    if ball is not None and matrix is not None:
                        try:
                            bx, by = project(matrix, [[ball["x"], ball["y"]]])[0]
                            if 0.0 <= bx <= length and 0.0 <= by <= width:
                                ball_pitch = [float(bx), float(by)]
                        except ValueError:
                            ball_pitch = None

                    # 3. Update possession state machine & event detector
                    possession = possession_engine.update(time_s, ball, rows, feet)
                    if possession["state"] == "controlled" and possession["team"] in team_possession_counts:
                        team_possession_counts[possession["team"]] += 1

                    anchor = rows[0].get("anchor_frame") if rows else None
                    emitted = event_engine.update(
                        time_s=time_s,
                        segment_id=segment,
                        possession=possession,
                        ball_pitch=ball_pitch,
                        continuous=bool(ball and ball.get("continuous", False)),
                        anchor=anchor,
                    )

                    # 4. Write enriched rows and frame log
                    for row in rows:
                        tid = int(row["track_id"])
                        item = {
                            **row,
                            "speed_kmh": float(row["speed_kmh"]) if row.get("speed_kmh") not in ("", None) else None,
                            "distance_step_m": (
                                float(row["distance_step_m"]) if row.get("distance_step_m") not in ("", None) else None
                            ),
                            "observed_distance_m": (
                                float(row["observed_distance_m"])
                                if row.get("observed_distance_m") not in ("", None)
                                else None
                            ),
                            "ball_x_px": ball["x"] if ball else None,
                            "ball_y_px": ball["y"] if ball else None,
                            "ball_pitch_x_m": ball_pitch[0] if ball_pitch else None,
                            "ball_pitch_y_m": ball_pitch[1] if ball_pitch else None,
                            "possession_state": possession["state"],
                            "possession_owner_id": possession["owner_id"],
                            "possession_team": possession["team"],
                            "in_possession": possession["state"] == "controlled" and possession["owner_id"] == tid,
                        }
                        csv_writer.writerow(item)

                    frame_log.write(
                        json.dumps(
                            {
                                "frame_index": index,
                                "timestamp_s": time_s,
                                "ball": ball,
                                "ball_pitch_m": ball_pitch,
                                "possession": possession,
                                "ankles_px": {str(k): v for k, v in feet.items()},
                                "events": emitted,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )

                    # 5. Optional video rendering
                    if writer is not None and radar is not None and annotator is not None:
                        cal_status = rows[0]["calibration_status"] if rows else ("anchor" if matrix is not None else "no_anchor")
                        radar_img = radar.render(rows, status=cal_status, units=units)
                        if ball_pitch is not None:
                            bp = radar.point(ball_pitch[0], ball_pitch[1])
                            cv2.circle(radar_img, bp, 5, (0, 215, 255), -1, cv2.LINE_AA)
                            cv2.circle(radar_img, bp, 6, (15, 15, 15), 1, cv2.LINE_AA)

                        annotated = annotator.annotate_phase4(
                            frame, tracks, rows, feet, ball, possession, emitted, index, segment
                        )
                        writer.write(radar.overlay(annotated, radar_img))

                    frames_done += 1
                    if frames_done % 400 == 0:
                        LOG.info("Phase 4 processed %d/%d frames", frames_done, count)

            pd.DataFrame(event_engine.events, columns=EVENT_COLUMNS).to_csv(output / "events.csv", index=False)
            total_controlled = sum(team_possession_counts.values())
            possession_summary = {
                "controlled_frames": total_controlled,
                "team_a_controlled_frames": team_possession_counts["team_a"],
                "team_b_controlled_frames": team_possession_counts["team_b"],
                "team_a_possession_pct": (
                    100.0 * team_possession_counts["team_a"] / total_controlled if total_controlled else None
                ),
                "team_b_possession_pct": (
                    100.0 * team_possession_counts["team_b"] / total_controlled if total_controlled else None
                ),
                "events_detected": len(event_engine.events),
                "passes_detected": sum(1 for e in event_engine.events if e["type"] == "pass_candidate"),
                "shots_detected": sum(1 for e in event_engine.events if e["type"] == "shot_candidate"),
            }
            write_json(output / "possession_summary.json", possession_summary)
            run_meta.update(status="completed", frames_processed=frames_done, **possession_summary)
        except BaseException as error:
            run_meta.update(status="failed", error_type=type(error).__name__)
            write_json(output / "run.json", run_meta)
            raise

        write_json(output / "run.json", run_meta)
        return output
