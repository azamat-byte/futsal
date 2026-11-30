"""Two passes: bounded color calibration, then sequential full-frame-rate tracking."""

from __future__ import annotations

from contextlib import ExitStack
import json
import logging
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import cv2
import pandas as pd

from futsal.broadcast_scene import BroadcastSceneManager
from .annotations import TrackingAnnotator
from .config import Phase1Config
from .detection import Detector, ball_detections, number_detections, person_detections
from .teams import JerseyColorExtractor, TeamClassifier, TemporalTeamAssigner, calibration_montage
from .tracking import PersonTracker, SceneCutDetector
from .video import VideoInfo, VideoReader, VideoWriter

LOG = logging.getLogger(__name__)
TRACK_COLUMNS = ["frame_index", "timestamp_s", "segment_id", "track_id", "role", "team",
                 "team_vote_fraction", "detection_confidence", "x1", "y1", "x2", "y2",
                 "foot_x_px", "foot_y_px"]
BALL_COLUMNS = ["frame_index", "timestamp_s", "confidence", "x1", "y1", "x2", "y2"]
NUMBER_COLUMNS = ["frame_index", "timestamp_s", "confidence", "x1", "y1", "x2", "y2"]


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class Phase1Pipeline:
    """One run per instance. Detector injection supports offline replay and testing."""

    def __init__(self, detector: Detector, config: Phase1Config, gate_broadcast_scenes: bool = True) -> None:
        self.detector, self.config = detector, config
        self.extractor = JerseyColorExtractor()
        self.classifier = TeamClassifier(config.teams)
        self.gate_broadcast_scenes = bool(gate_broadcast_scenes)
        self.scene_manager = BroadcastSceneManager(confirm_tactical_frames=3)
        self._scene_gating_active = False

    def calibrate(self, video: Path, output: Path, start_frame: int, max_frames: int | None) -> None:
        features, crops, cal_frames = [], [], []
        tactical_ref_frames: list = []
        cfg = self.config.teams
        span = cfg.calibration_frames * cfg.calibration_stride
        if max_frames is not None:
            span = min(span, max_frames)
        with VideoReader(video) as reader:
            raw_crops = []
            for _, frame in reader.frames(start_frame, limit=span, stride=cfg.calibration_stride):
                cr = BroadcastSceneManager.compute_court_ratio(frame)
                people = person_detections(self.detector.detect(frame), self.config.detector.nms_iou)
                med_h, max_h = BroadcastSceneManager.compute_box_height_ratios(people.xyxy, frame.shape[0])
                is_wide_arena = (
                    cr >= self.scene_manager.min_court_ratio
                    and len(people) >= 2
                    and med_h <= self.scene_manager.max_box_height_ratio
                    and max_h <= self.scene_manager.max_single_box_height_ratio
                )
                if is_wide_arena:
                    tactical_ref_frames.append(frame)
                if len(cal_frames) < 12 and (is_wide_arena or cr < self.scene_manager.min_court_ratio):
                    cal_frames.append(frame)
                # Skip obvious close-ups during jersey calibration when wide broadcast frames exist
                if max_h > self.scene_manager.max_single_box_height_ratio and tactical_ref_frames:
                    continue
                for i in range(len(people)):
                    if people.data["role"][i] != "player" or people.confidence[i] < cfg.calibration_confidence:
                        continue
                    crop = self.extractor.crop(frame, people.xyxy[i])
                    if crop is not None:
                        raw_crops.append(crop)
                    if len(raw_crops) >= cfg.max_samples:
                        break
                if len(raw_crops) >= cfg.max_samples:
                    break
        if self.gate_broadcast_scenes and len(tactical_ref_frames) >= 2:
            self.scene_manager.calibrate_reference(tactical_ref_frames)
            self._scene_gating_active = True
            self.extractor.set_court_background(tactical_ref_frames)
            LOG.info("Calibrated broadcast scene reference from %d wide-angle frames", len(tactical_ref_frames))
        else:
            self._scene_gating_active = False
            self.extractor.set_court_background(cal_frames)
        for crop in raw_crops:
            features.append(self.extractor.from_crop(crop))
            crops.append(cv2.resize(crop, (48, 64)))
        self.classifier.fit(features)
        write_json(output / "teams.json", self.classifier.report())
        montage = calibration_montage(self.classifier, features, crops)
        ok, jpg = cv2.imencode(".jpg", montage)
        if not ok:
            raise OSError("Could not encode calibration review image")
        # imwrite does not reliably handle Unicode paths in every Windows OpenCV build.
        jpg.tofile(str(output / "calibration.jpg"))
        LOG.info("Calibrated %d jersey crops; review %s", len(features), output / "calibration.jpg")

    def run(self, video: Path, output: Path, start_frame: int = 0, max_frames: int | None = None,
            calibration_start: int | None = None, cut_frames: tuple[int, ...] = (),
            render_video: bool = True) -> Path:
        if start_frame < 0 or (max_frames is not None and max_frames < 1):
            raise ValueError("start_frame must be >= 0 and max_frames must be > 0")
        if calibration_start is not None and calibration_start < 0:
            raise ValueError("calibration_start must be >= 0")
        if any(frame < 0 for frame in cut_frames):
            raise ValueError("Cut frame indices must be nonnegative")
        video, output = video.resolve(), output.resolve()
        # Validate the input before creating any output. Existing runs are never overwritten.
        with VideoReader(video) as reader:
            assert reader.info is not None
            info = reader.info
        output.mkdir(parents=True, exist_ok=False)
        manifest = {
            "status": "running", "source": str(video), "video": asdict(info),
            "start_frame": start_frame, "max_frames": max_frames,
            "calibration_start": start_frame if calibration_start is None else calibration_start,
            "manual_cut_frames": list(cut_frames), "config": self.config.to_dict(),
            "versions": {name: version(name) for name in
                         ("numpy", "opencv-python", "pandas", "scikit-learn", "supervision", "requests")},
            "timestamp_basis": "CFR: absolute source frame_index / fps",
            "audio": False, "team_labels_reviewed": False, "render_video": render_video,
            "gate_broadcast_scenes": self.gate_broadcast_scenes,
        }
        write_json(output / "run.json", manifest)
        try:
            LOG.info("Calibrating shirt colors")
            self.calibrate(video, output, manifest["calibration_start"],
                           max_frames if calibration_start is None else None)
            frames, observations, segments, ball_obs, scene_stats = self._process(
                video, output, info, start_frame, max_frames, cut_frames, render_video=render_video
            )
            manifest.update(
                status="completed", frames_processed=frames, observations=observations,
                ball_observations=ball_obs, segments=segments, **scene_stats,
            )
        except BaseException as error:
            # Mark partial files as failed, never masquerade as a completed match.
            manifest.update(status="failed", error_type=type(error).__name__)
            write_json(output / "run.json", manifest)
            raise
        write_json(output / "run.json", manifest)
        return output

    def _process(self, video: Path, output: Path, info: VideoInfo, start: int,
                 limit: int | None, cut_frames: tuple[int, ...],
                 render_video: bool = True) -> tuple[int, int, int, int, dict]:
        tracker = PersonTracker(self.config.tracking, info.fps)
        cut_detector = SceneCutDetector(self.config.tracking.cut_threshold)
        assigner = TemporalTeamAssigner(self.config.teams, info.fps)
        annotator = TrackingAnnotator() if render_video else None
        manual_cuts = set(cut_frames)
        pending: list[dict] = []
        pending_balls: list[dict] = []
        pending_numbers: list[dict] = []
        total = ball_total = number_total = processed = 0
        tactical_frames = paused_frames = detector_skipped_frames = 0
        csv_path = output / "tracks.csv"
        balls_csv_path = output / "balls.csv"
        numbers_csv_path = output / "numbers.csv"
        scenes_path = output / "scenes.jsonl"
        pd.DataFrame(columns=TRACK_COLUMNS).to_csv(csv_path, index=False)
        pd.DataFrame(columns=BALL_COLUMNS).to_csv(balls_csv_path, index=False)
        pd.DataFrame(columns=NUMBER_COLUMNS).to_csv(numbers_csv_path, index=False)
        with ExitStack() as stack:
            reader = stack.enter_context(VideoReader(video))
            writer = stack.enter_context(VideoWriter(output / "annotated.mp4", info)) if render_video else None
            scenes_log = stack.enter_context(scenes_path.open("w", encoding="utf-8"))
            for index, frame in reader.frames(start, limit):
                changed = cut_detector.update(frame)
                is_manual_cut = index in manual_cuts
                if self._scene_gating_active:
                    should_detect, decision = self.scene_manager.pre_check(frame, index)
                    if not should_detect and decision is not None:
                        paused_frames += 1
                        detector_skipped_frames += 1
                        scenes_log.write(json.dumps(asdict(decision), allow_nan=False) + "\n")
                        if writer is not None:
                            paused_frame = frame.copy()
                            sh = paused_frame.shape[0]
                            cv2.rectangle(paused_frame, (14, sh - 48), (430, sh - 16), (20, 25, 30), -1)
                            cv2.putText(
                                paused_frame,
                                "TRACKING PAUSED | Replay / Close-up",
                                (24, sh - 26),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (100, 210, 255),
                                1,
                                cv2.LINE_AA,
                            )
                            writer.write(paused_frame)
                        processed += 1
                        if processed % 100 == 0:
                            LOG.info(
                                "Processed %d frames; %d person obs; %d ball obs; %d paused",
                                processed, total, ball_total, paused_frames,
                            )
                        continue
                    raw_dets = self.detector.detect(frame)
                    people = person_detections(raw_dets, self.config.detector.nms_iou)
                    decision = self.scene_manager.update(frame, index, boxes_xyxy=people.xyxy)
                    scenes_log.write(json.dumps(asdict(decision), allow_nan=False) + "\n")
                    if not decision.is_tactical:
                        paused_frames += 1
                        if writer is not None:
                            paused_frame = frame.copy()
                            sh = paused_frame.shape[0]
                            cv2.rectangle(paused_frame, (14, sh - 48), (430, sh - 16), (20, 25, 30), -1)
                            cv2.putText(
                                paused_frame,
                                "TRACKING PAUSED | Replay / Close-up",
                                (24, sh - 26),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (100, 210, 255),
                                1,
                                cv2.LINE_AA,
                            )
                            writer.write(paused_frame)
                        processed += 1
                        if processed % 100 == 0:
                            LOG.info(
                                "Processed %d frames; %d person obs; %d ball obs; %d paused",
                                processed, total, ball_total, paused_frames,
                            )
                        continue
                    tactical_frames += 1
                    if processed and (decision.reinitialized or changed or is_manual_cut):
                        tracker.reset_segment()
                        assigner.reset()
                        LOG.info("Broadcast resumed / identity boundary at frame %d", index)
                else:
                    if processed and (changed or is_manual_cut):
                        tracker.reset_segment()
                        assigner.reset()
                        LOG.info("Identity boundary at frame %d", index)
                    raw_dets = self.detector.detect(frame)
                    people = person_detections(raw_dets, self.config.detector.nms_iou)
                    tactical_frames += 1
                    scenes_log.write(json.dumps({
                        "frame_index": int(index),
                        "scene_label": BroadcastSceneManager.TACTICAL_LABEL,
                        "is_tactical": True,
                        "is_hard_cut": bool(changed or is_manual_cut),
                        "reinitialized": bool(processed and (changed or is_manual_cut)),
                        "segment_id": int(tracker.segment_id),
                        "court_ratio": 1.0,
                        "median_box_height_ratio": 0.0,
                        "content_delta": 0.0,
                        "reference_distance": 0.0,
                        "detector_skipped": False,
                    }, allow_nan=False) + "\n")

                balls = ball_detections(raw_dets)
                for b_i in range(len(balls)):
                    bx1, by1, bx2, by2 = map(float, balls.xyxy[b_i])
                    pending_balls.append(dict(
                        frame_index=index,
                        timestamp_s=index / info.fps,
                        confidence=float(balls.confidence[b_i]),
                        x1=bx1, y1=by1, x2=bx2, y2=by2,
                    ))
                ball_total += len(balls)
                numbers = number_detections(raw_dets)
                for n_i in range(len(numbers)):
                    nx1, ny1, nx2, ny2 = map(float, numbers.xyxy[n_i])
                    pending_numbers.append(dict(
                        frame_index=index,
                        timestamp_s=index / info.fps,
                        confidence=float(numbers.confidence[n_i]),
                        x1=nx1, y1=ny1, x2=nx2, y2=ny2,
                    ))
                number_total += len(numbers)
                tracks = tracker.update(people)  # Empty frames still advance ByteTrack's clock.
                assigner.prune(index)
                teams: list[str] = []
                for i in range(len(tracks)):
                    track_id = int(tracks.tracker_id[i])
                    role = str(tracks.data["role"][i])
                    candidate = "unknown"
                    if role == "player":
                        feature = self.extractor.extract(frame, tracks.xyxy[i])
                        candidate = self.classifier.predict(feature)
                    team, agreement = assigner.update(track_id, candidate, index)
                    if role != "player":
                        # A goalkeeper role is not a team affiliation.
                        team, agreement = "unknown", 0.0
                        assigner.histories.pop(track_id, None)
                    teams.append(team)
                    x1, y1, x2, y2 = map(float, tracks.xyxy[i])
                    pending.append(dict(frame_index=index, timestamp_s=index / info.fps,
                                        segment_id=tracker.segment_id, track_id=track_id, role=role, team=team,
                                        team_vote_fraction=agreement,
                                        detection_confidence=float(tracks.confidence[i]),
                                        x1=x1, y1=y1, x2=x2, y2=y2,
                                        foot_x_px=(x1 + x2) / 2, foot_y_px=y2))
                if writer is not None and annotator is not None:
                    writer.write(annotator.annotate(frame, tracks, teams, index, tracker.segment_id))
                total += len(tracks)
                processed += 1
                if len(pending) >= 1000:
                    pd.DataFrame(pending, columns=TRACK_COLUMNS).to_csv(csv_path, mode="a", header=False, index=False)
                    pending.clear()
                if len(pending_balls) >= 1000:
                    pd.DataFrame(pending_balls, columns=BALL_COLUMNS).to_csv(
                        balls_csv_path, mode="a", header=False, index=False
                    )
                    pending_balls.clear()
                if len(pending_numbers) >= 1000:
                    pd.DataFrame(pending_numbers, columns=NUMBER_COLUMNS).to_csv(
                        numbers_csv_path, mode="a", header=False, index=False
                    )
                    pending_numbers.clear()
                if processed % 100 == 0:
                    LOG.info(
                        "Processed %d frames; %d person obs; %d ball obs; %d number obs; %d paused",
                        processed, total, ball_total, number_total, paused_frames,
                    )
        if not processed:
            raise ValueError("No frames were decoded in the selected segment")
        if pending:
            pd.DataFrame(pending, columns=TRACK_COLUMNS).to_csv(csv_path, mode="a", header=False, index=False)
        if pending_balls:
            pd.DataFrame(pending_balls, columns=BALL_COLUMNS).to_csv(
                balls_csv_path, mode="a", header=False, index=False
            )
        if pending_numbers:
            pd.DataFrame(pending_numbers, columns=NUMBER_COLUMNS).to_csv(
                numbers_csv_path, mode="a", header=False, index=False
            )
        if render_video:
            # Reopen the completed output to detect common codec/disk failures.
            with VideoReader(output / "annotated.mp4") as check:
                assert check.info is not None
                if check.info.frame_count != processed or not next(check.frames(limit=1), None):
                    raise OSError("Encoded video verification failed")
        scene_stats = {
            "scene_gating_active": self._scene_gating_active,
            "tactical_frames": tactical_frames,
            "paused_frames": paused_frames,
            "detector_skipped_frames": detector_skipped_frames,
            "number_observations": number_total,
        }
        return processed, total, tracker.segment_id + 1, ball_total, scene_stats
