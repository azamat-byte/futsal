"""Regression and integration tests for the unified Roboflow futsal pipeline upgrades."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from futsal.match.events import EventEngine
from futsal.match.pose import FootAnchorEstimator
from futsal.match.spatial import MovementEngine
from futsal.phase1.config import Phase1Config, TeamConfig
from futsal.phase1.detection import parse_predictions, resolve_sdk_model_id
from futsal.phase1.pipeline import Phase1Pipeline
from futsal.phase2.calibration import fingerprint
from futsal.phase2.pipeline import Phase2Pipeline, stabilize_teams_and_goalkeepers
from futsal.phase3.pipeline import Phase3Pipeline
from futsal.phase4.pipeline import CachedBallDetector, Phase4Pipeline, interpolate_ball_sequence
from futsal.phase5.pipeline import Phase5Pipeline
from futsal.reid_boundary import PlayerIdentityManager
from futsal.telemetry_sqlite import TelemetrySQLiteStreamer
from futsal.visuals import generate_all_charts


def test_resolve_sdk_model_id_handles_user_rfdetr_models() -> None:
    assert resolve_sdk_model_id("s-workspace-bimfr/new_futsal-2-rfdetr-medium-t1") == "new_futsal/2"
    assert resolve_sdk_model_id("abc-dctfs/new_futsal-z76hb-1-rfdetr-small-t1") == "new_futsal-z76hb/1"
    assert (
        resolve_sdk_model_id("s-workspace-bimfr/keypoints-ovj9c-11-rfdetr-keypoint-two-stage-t1")
        == "keypoints-ovj9c/11"
    )
    assert resolve_sdk_model_id("new_futsal/2") == "new_futsal/2"


def test_reid_preserves_track_id_and_avoids_hardcoded_roster_names() -> None:
    mgr = PlayerIdentityManager()
    crop = np.full((80, 40, 3), (40, 200, 220), dtype=np.uint8)
    mgr.register_known_vote(31, "team_a", 12, frame_index=0, crop_bgr=crop)
    mgr.register_known_vote(31, "team_a", 12, frame_index=3, crop_bgr=crop)
    mgr.register_known_vote(42, "team_b", 12, frame_index=0, crop_bgr=crop)
    mgr.register_known_vote(42, "team_b", 12, frame_index=3, crop_bgr=crop)

    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    rows = [
        {"track_id": 31, "team": "team_a", "role": "player", "x1": 20, "y1": 20, "x2": 60, "y2": 100},
        {"track_id": 42, "team": "team_b", "role": "player", "x1": 140, "y1": 20, "x2": 180, "y2": 100},
    ]
    out = mgr.update_frame(frame, rows, frame_index=10)
    # Unique raw ByteTrack IDs are preserved even when opposing players both wear #12
    assert [r["track_id"] for r in out] == [31, 42]
    assert [r["jersey_number"] for r in out] == [12, 12]
    # No hardcoded Brazil/Argentina names ("Arthur" / "Kiki Vaporaki") leak onto arbitrary matches
    assert [r["player_name"] for r in out] == ["#12", "#12"]

    # Retroactive backfill propagates confirmed jersey numbers back to earlier frames of the same track
    earlier = [
        {"frame_index": 0, "track_id": 31, "raw_tracker_id": 31, "team": "team_a", "jersey_number": None},
        {"frame_index": 0, "track_id": 42, "raw_tracker_id": 42, "team": "team_b", "jersey_number": None},
    ]
    filled = mgr.backfill_identities(earlier)
    assert [r["jersey_number"] for r in filled] == [12, 12]
    assert [r["profile_id"] for r in filled] == ["Team A:#12", "Team B:#12"]


def test_sqlite_string_false_in_possession_does_not_overcount(tmp_path: Path) -> None:
    db = tmp_path / "telemetry.db"
    with TelemetrySQLiteStreamer(db) as streamer:
        streamer.stream_frame(
            frame_id=10,
            timestamp_s=0.33,
            rows=[
                {
                    "track_id": 101, "team": "team_a", "jersey_number": 7, "player_name": "#7",
                    "is_active": "True", "pitch_x_m": 15.0, "pitch_y_m": 10.0,
                    "speed_kmh": 12.0, "distance_step_m": 0.4,
                    "possession_state": "controlled", "in_possession": "True",
                },
                {
                    "track_id": 102, "team": "team_a", "jersey_number": 9, "player_name": "#9",
                    "is_active": "True", "pitch_x_m": 20.0, "pitch_y_m": 8.0,
                    "speed_kmh": 10.0, "distance_step_m": 0.3,
                    "possession_state": "controlled", "in_possession": "False",
                },
            ],
            possession={"state": "controlled", "owner_id": 101, "team": "team_a"},
        )
        totals = {r["jersey_number"]: r for r in streamer.query_player_match_totals()}
        assert totals[7]["possession_frames"] == 1
        assert totals[9]["possession_frames"] == 0


def test_movement_engine_suppresses_jitter_spikes() -> None:
    engine = MovementEngine(window=5, max_gap_s=0.25, max_speed_mps=10.0)
    # Player jogging smoothly at 2 m/s (7.2 km/h) with one 0.6m homography jitter blip at frame 3
    xs = [10.0, 10.2, 10.4, 11.2, 10.8, 11.0, 11.2, 11.4]
    speeds = []
    for i, x in enumerate(xs):
        out = engine.update(
            {"segment_id": 0, "track_id": 1, "team": "team_a", "position_valid": True, "pitch_x_m": x, "pitch_y_m": 10.0},
            time_s=i * 0.1,
            anchor=0 if i < 4 else 4,  # anchor refreshes smoothly mid-run
        )
        if out["speed_kmh"] is not None:
            speeds.append(out["speed_kmh"])
    assert speeds
    # Must NOT produce a bogus 35-43 km/h spike!
    assert max(speeds) < 15.0


def test_event_engine_survives_anchor_refresh_and_short_ball_drop() -> None:
    engine = EventEngine(length=40.0, width=20.0)
    p1 = {"state": "controlled", "owner_id": 1, "team": "team_a"}
    free = {"state": "free_ball", "owner_id": None, "team": None}
    p2 = {"state": "controlled", "owner_id": 2, "team": "team_a"}

    engine.update(0.0, 0, p1, [10.0, 10.0], True, anchor=0)
    engine.update(0.1, 0, p1, [10.1, 10.0], True, anchor=0)
    # Anchor switches from 0 -> 15 AND ball drops for 1 frame mid-pass
    engine.update(0.2, 0, free, None, False, anchor=15)
    emitted = engine.update(0.4, 0, p2, [16.0, 10.0], True, anchor=15)
    assert len(emitted) == 1
    assert emitted[0]["type"] == "pass_candidate"
    assert emitted[0]["source_id"] == 1
    assert emitted[0]["receiver_id"] == 2


def test_interpolate_ball_sequence_bridges_short_gaps_only_within_segment() -> None:
    seq = {
        0: {"x": 100.0, "y": 100.0, "confidence": 0.9, "box": [95, 95, 105, 105], "continuous": False},
        1: None,
        2: None,
        3: {"x": 130.0, "y": 100.0, "confidence": 0.8, "box": [125, 95, 135, 105], "continuous": False},
        4: None,
        5: {"x": 200.0, "y": 100.0, "confidence": 0.9, "box": [195, 95, 205, 105], "continuous": False},
    }
    segs = {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 1}
    bridged = interpolate_ball_sequence(seq, segs, max_gap_frames=3, max_jump_px=200.0)
    assert bridged[1] is not None and bridged[1]["x"] == pytest.approx(110.0)
    assert bridged[2] is not None and bridged[2]["x"] == pytest.approx(120.0)
    assert bridged[3]["continuous"] is True
    # Must NOT bridge across segment cut (seg 0 -> seg 1)
    assert bridged[4] is None


def test_stabilize_teams_uses_unbiased_majority_and_dynamic_midpoint() -> None:
    # A player with 15 team_a votes and 60 team_b votes MUST lock to team_b (no yellow-bias hack)
    rows_by_frame = []
    for f in range(75):
        tm = "team_a" if f < 15 else "team_b"
        rows_by_frame.append((f, [
            {"segment_id": 0, "track_id": 1, "role": "player", "team": tm, "foot_x_px": 200.0, "team_vote_fraction": 0.8},
            {"segment_id": 0, "track_id": 2, "role": "goalkeeper", "team": "unknown", "foot_x_px": 560.0, "team_vote_fraction": 0.0},
        ]))
    out = stabilize_teams_and_goalkeepers(rows_by_frame, frame_width=640.0)
    assert out[0][1][0]["team"] == "team_b"
    assert out[0][1][1]["team"] in {"team_a", "team_b"}


def test_end_to_end_cached_balls_no_intermediate_videos_and_charts(tmp_path: Path) -> None:
    """Full Phases 1 -> 2 -> 3 -> 4 (cached balls + FootAnchorEstimator) -> 5 (broadcast + radar) -> charts."""
    video = tmp_path / "match.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (480, 300))
    assert writer.isOpened()
    rng = np.random.default_rng(7)
    base = np.full((300, 480, 3), 75, np.uint8)
    for x, y in rng.integers([25, 40], [420, 220], (300, 2)):
        cv2.circle(base, (int(x), int(y)), 2, (215, 215, 215), -1)

    for f in range(16):
        frame = base.copy()
        # Team A (red) player 1 at x=120..150, Team A player 2 at x=240, Team B (blue) at x=340
        cv2.rectangle(frame, (110 + f * 2, 70), (134 + f * 2, 150), (0, 0, 235), -1)
        cv2.rectangle(frame, (230, 80), (254, 160), (0, 0, 235), -1)
        cv2.rectangle(frame, (340 - f, 80), (364 - f, 160), (235, 0, 0), -1)
        writer.write(frame)
    writer.release()

    class _SynthDetector:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, frame: np.ndarray):
            self.calls += 1
            rows = []
            for ch, role in ((2, "player"), (0, "player")):
                mask = (frame[:, :, ch] > 180) & (np.delete(frame, ch, axis=2).max(axis=2) < 90)
                cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts:
                    x, y, w, h = cv2.boundingRect(c)
                    if w > 10 and h > 20:
                        rows.append({"x": x + w / 2, "y": y + h / 2, "width": w, "height": h,
                                     "confidence": 0.95, "class": role, "class_id": 1})
            # Synthetic ball moving from player 1 toward player 2
            bx = 122.0 + min(self.calls, 16) * 7.5
            rows.append({"x": bx, "y": 150.0, "width": 10, "height": 10,
                         "confidence": 0.92, "class": "ball", "class_id": 0})
            return parse_predictions({"predictions": rows}, frame.shape, Phase1Config().detector)

    p1_dir = tmp_path / "p1"
    cfg = Phase1Config(teams=TeamConfig(calibration_frames=6, calibration_stride=2, min_samples=10))
    Phase1Pipeline(_SynthDetector(), cfg).run(video, p1_dir, max_frames=16, render_video=False)
    assert (p1_dir / "tracks.csv").is_file()
    assert (p1_dir / "balls.csv").is_file()
    assert not (p1_dir / "annotated.mp4").exists()  # skipped intermediate video!

    cal_path = tmp_path / "calibration.json"
    cal_path.write_text(json.dumps({
        "schema_version": 1,
        "source_sha256": fingerprint(video),
        "image_size": [480, 300],
        "pitch_size_m": [40, 20],
        "scale_verified": False,
        "anchors": [{
            "frame_index": 0,
            "reviewed": True,
            "pitch_points": [[0, 0], [40, 0], [40, 20], [0, 20]],
            "image_points": [[20, 30], [420, 30], [420, 230], [20, 230]],
            "check_pitch_points": [[20, 0], [20, 20]],
            "check_image_points": [[220, 30], [220, 230]],
        }],
    }), encoding="utf-8")

    p2_dir = tmp_path / "p2"
    Phase2Pipeline().run(p1_dir, cal_path, p2_dir, render_video=False)
    assert not (p2_dir / "tactical.mp4").exists()

    p3_dir = tmp_path / "p3"
    Phase3Pipeline(smoothing_window=3).run(p2_dir, p3_dir, render_video=False)
    assert not (p3_dir / "tactical_spatial.mp4").exists()

    p4_dir = tmp_path / "p4"
    Phase4Pipeline(CachedBallDetector(p1_dir / "balls.csv"), FootAnchorEstimator(), confirm_s=0.05).run(
        p2_dir, p4_dir, phase3=p3_dir, render_video=False
    )
    assert not (p4_dir / "tactical_events.mp4").exists()
    assert json.loads((p4_dir / "run.json").read_text())["cached_balls"] is True

    p5_dir = tmp_path / "p5"
    Phase5Pipeline(smoothing_window=3).run(p2_dir, p5_dir, phase3=p3_dir, phase4=p4_dir)
    assert (p5_dir / "broadcast_tactical.mp4").is_file()
    assert (p5_dir / "radar.mp4").is_file()
    assert (p5_dir / "tactical_timeline.csv").is_file()
    assert (p5_dir / "telemetry.db").is_file()

    charts = generate_all_charts(p5_dir)
    assert set(charts) == {"team_heatmaps", "pass_shot_map", "tactical_timeline", "player_physical"}
    for path in charts.values():
        assert path.is_file() and path.stat().st_size > 2000


def test_flagship_colab_notebook_is_valid_and_has_no_hardcoded_secret() -> None:
    import ast
    import re
    from futsal.roboflow_keypoints import DEFAULT_DETECTION_MODEL_ID, DEFAULT_KEYPOINT_MODEL_ID

    nb_path = Path("notebooks/futsal_colab.ipynb")
    assert nb_path.is_file()
    raw = nb_path.read_text(encoding="utf-8")
    assert re.search(r'ROBOFLOW_(?:KEYPOINT_|DETECTION_)?API_KEY["\']\s*\]?\s*=\s*["\'][A-Za-z0-9_-]{12,}["\']', raw) is None
    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 10
    assert DEFAULT_DETECTION_MODEL_ID in raw
    assert DEFAULT_KEYPOINT_MODEL_ID in raw
    assert "ROBOFLOW_KEYPOINT_API_KEY" in raw
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            code = "".join(
                (
                    line
                    if not line.lstrip().startswith(("!", "%"))
                    else f"{line[: len(line) - len(line.lstrip())]}pass\n"
                )
                for line in cell["source"]
            )
            ast.parse(code, filename=f"futsal_colab_cell_{idx}")


def test_phase1_broadcast_scene_gating_skips_detection_during_closeup_and_resumes(tmp_path: Path) -> None:
    """Verify Phase1Pipeline genuinely stops calling detector & tracker on close-ups and resumes on wide camera."""
    video = tmp_path / "broadcast_with_closeup.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (480, 270))
    assert writer.isOpened()

    # Wide broadcast frame: dark stands in top 25%, blue court in lower 75%, small red & yellow players
    wide = np.full((270, 480, 3), (20, 20, 25), dtype=np.uint8)
    wide[68:, :] = (210, 130, 30)  # Blue FIFA court in BGR
    cv2.rectangle(wide, (80, 120), (104, 175), (0, 0, 235), -1)     # Red player (~20% height)
    cv2.rectangle(wide, (160, 130), (184, 185), (0, 0, 235), -1)    # Red player
    cv2.rectangle(wide, (280, 120), (304, 175), (0, 230, 235), -1)  # Yellow player
    cv2.rectangle(wide, (350, 130), (374, 185), (0, 230, 235), -1)  # Yellow player

    # Close-up frame: bright blue court fills ALL 100% including top band + giant zoomed player
    closeup = np.full((270, 480, 3), (210, 130, 30), dtype=np.uint8)
    cv2.rectangle(closeup, (160, 20), (320, 260), (0, 230, 235), -1)

    # Frames 0..19 wide, 20..34 closeup (15 frames), 35..49 wide
    for i in range(50):
        writer.write(closeup if 20 <= i < 35 else wide)
    writer.release()

    class _CountingDetector:
        def __init__(self) -> None:
            self.process_calls = 0
            self.in_process = False

        def detect(self, frame: np.ndarray):
            if self.in_process:
                self.process_calls += 1
            rows = []
            # Detect small red/yellow boxes (wide) or large box (closeup)
            red_mask = (frame[:, :, 2] > 180) & (frame[:, :, 1] < 80) & (frame[:, :, 0] < 80)
            yel_mask = (frame[:, :, 2] > 180) & (frame[:, :, 1] > 180) & (frame[:, :, 0] < 80)
            for mask in (red_mask, yel_mask):
                cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts:
                    x, y, w, h = cv2.boundingRect(c)
                    if w > 10 and h > 20:
                        rows.append({"x": x + w / 2, "y": y + h / 2, "width": w, "height": h,
                                     "confidence": 0.95, "class": "player", "class_id": 1})
            return parse_predictions({"predictions": rows}, frame.shape, Phase1Config().detector)

    det = _CountingDetector()
    cfg = Phase1Config(teams=TeamConfig(calibration_frames=6, calibration_stride=2, min_samples=10))
    pipe = Phase1Pipeline(det, cfg, gate_broadcast_scenes=True)
    orig_process = pipe._process

    def _wrapped_process(*args, **kwargs):
        det.in_process = True
        return orig_process(*args, **kwargs)

    pipe._process = _wrapped_process  # type: ignore[method-assign]
    out_dir = tmp_path / "p1_gated"
    pipe.run(video, out_dir, max_frames=50, render_video=False)

    manifest = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["scene_gating_active"] is True
    assert manifest["paused_frames"] >= 15
    assert manifest["detector_skipped_frames"] >= 15
    # Detector was NOT called on the 15 close-up frames!
    assert det.process_calls <= 35

    tracks = pd.read_csv(out_dir / "tracks.csv")
    # Zero tracking rows emitted during close-up frames 20..34
    assert tracks[(tracks["frame_index"] >= 20) & (tracks["frame_index"] < 35)].empty
    # Fresh track IDs after broadcast returns (>= 37)
    before_ids = set(tracks[tracks["frame_index"] < 20]["track_id"])
    after_ids = set(tracks[tracks["frame_index"] >= 38]["track_id"])
    assert before_ids and after_ids and before_ids.isdisjoint(after_ids)


def test_abstain_prompt_has_no_digits_and_parser_rejects_abstentions() -> None:
    import re
    from futsal.player_id_ocr import ABSTAIN_VLM_PROMPT, parse_jersey_digits

    assert not re.search(r"\d", ABSTAIN_VLM_PROMPT), "ABSTAIN_VLM_PROMPT must not contain literal digits!"
    assert parse_jersey_digits("NONE") is None
    assert parse_jersey_digits("Not visible on shirt") is None
    assert parse_jersey_digits("Too blurry / unclear") is None
    assert parse_jersey_digits("1 or 2") is None
    assert parse_jersey_digits("8", max_number=14) == 8
    assert parse_jersey_digits("14", max_number=14) == 14
    assert parse_jersey_digits("18", max_number=14) is None


def test_track_jersey_resolver_hungarian_and_fragment_stitching() -> None:
    from futsal.reid_boundary import TrackJerseyResolver

    # Build a crisp high-contrast synthetic frame with distinct textures per player box
    frame = np.full((300, 500, 3), 120, dtype=np.uint8)
    for x0, seed in ((40, 1), (160, 2), (280, 3)):
        rng = np.random.default_rng(seed)
        patch = rng.integers(0, 255, size=(100, 50, 3), dtype=np.uint8)
        frame[80:180, x0 : x0 + 50] = patch

    # Tag each crop deterministically via pixel [0, 0] encoded in our fake OCR
    # Track 1 (frames 0..30, Team A): reads [8, 8, 8]
    # Track 2 (frames 0..30, Team A, overlaps Track 1): reads [8, 5, 5] -> Hungarian gives Track 1=#8, Track 2=#5!
    # Track 3 (frames 60..90, Team A, DISJOINT from Track 1): reads [8, 8, 8] -> stitches onto #8!
    class _FakeOCR:
        def __init__(self) -> None:
            self.calls: dict[int, int] = {}

        def read_number(self, crop: np.ndarray) -> int | None:
            # Identify player by crop mean blue channel
            mean_val = float(crop.mean())
            if mean_val < 90:
                idx = 1
            elif mean_val < 170:
                idx = 2
            else:
                idx = 3
            c = self.calls.get(idx, 0)
            self.calls[idx] = c + 1
            if idx == 1:
                return 8
            if idx == 2:
                return 8 if c == 0 else 5
            return 8

    # Make distinct intensity strips with high checkerboard sharpness
    f1 = np.zeros((300, 500, 3), dtype=np.uint8)
    checker = ((np.indices((100, 50)).sum(axis=0)) % 2).astype(np.uint8)
    f1[80:180, 40:90] = (checker * 60 + 10)[:, :, None]     # mean ~40 (<90)
    f1[80:180, 160:210] = (checker * 80 + 90)[:, :, None]   # mean ~130 (90..170)
    f1[80:180, 280:330] = (checker * 60 + 185)[:, :, None]  # mean ~215 (>170)

    resolver = TrackJerseyResolver(ocr=_FakeOCR(), top_k=3, min_frame_gap=5, min_votes=2, min_agreement=0.4)
    all_rows = []
    for fi in range(0, 30, 5):
        frows = [
            {"frame_index": fi, "segment_id": 0, "track_id": 1, "team": "team_a", "role": "player", "x1": 40, "y1": 80, "x2": 90, "y2": 180},
            {"frame_index": fi, "segment_id": 0, "track_id": 2, "team": "team_a", "role": "player", "x1": 160, "y1": 80, "x2": 210, "y2": 180},
        ]
        resolver.collect_frame(f1, frows, fi)
        all_rows.extend(frows)
    for fi in range(60, 90, 5):
        frows = [
            {"frame_index": fi, "segment_id": 0, "track_id": 3, "team": "team_a", "role": "player", "x1": 280, "y1": 80, "x2": 330, "y2": 180},
        ]
        resolver.collect_frame(f1, frows, fi)
        all_rows.extend(frows)

    assigned = resolver.resolve()
    assert assigned[(0, 1)][1] == 8
    assert assigned[(0, 2)][1] == 5
    # Disjoint fragment Track 3 stitches cleanly onto jersey #8!
    assert assigned[(0, 3)][1] == 8
    assert sorted(resolver.profiles[("Team A", 8)].historical_tracker_ids) == [1, 3]

    enriched = resolver.apply_to_rows(all_rows)
    assert all(r["jersey_number"] == 8 for r in enriched if r["track_id"] in (1, 3))
    assert all(r["jersey_number"] == 5 for r in enriched if r["track_id"] == 2)


def test_shot_event_detector_rejects_stationary_ball() -> None:
    from futsal.telemetry_sqlite import ShotEventDetector

    det = ShotEventDetector()
    shooter = [
        {
            "track_id": 7,
            "team": "team_a",
            "jersey_number": 7,
            "player_name": "Dyego",
            "pitch_x_m": 38.5,
            "pitch_y_m": 10.0,
            "speed_kmh": 18.0,
            "is_active": True,
        }
    ]
    poss = {"owner_id": 7, "team": "team_a"}
    # Stationary ball inside goal mouth must NOT trigger a shot even if a nearby player is sprinting
    assert det.update(1, 0.1, shooter, (39.6, 10.0), poss) is None
    assert det.update(2, 0.2, shooter, (39.6, 10.0), poss) is None

    # Genuine fast strike into goal mouth DOES trigger a shot
    assert det.update(10, 1.0, shooter, (36.5, 10.0), poss) is None
    ev = det.update(11, 1.2, shooter, (39.7, 10.0), poss)
    assert ev is not None
    assert ev["event_type"] == "Shot Made"
    assert ev["team"] == "Team A"
    assert ev["jersey_number"] == 7
    assert ev["ball_speed_mps"] >= 3.0


def test_number_class_parsing_and_ios_matching() -> None:
    from futsal.phase1.config import DetectorConfig
    from futsal.phase1.detection import ball_detections, number_detections, parse_predictions, person_detections
    from futsal.reid_boundary import match_numbers_to_players_ios

    payload = {
        "predictions": [
            {"class": "player", "class_id": 0, "x": 100, "y": 150, "width": 60, "height": 140, "confidence": 0.92},
            {"class": "player", "class_id": 0, "x": 260, "y": 150, "width": 60, "height": 140, "confidence": 0.91},
            {"class": "numbers", "class_id": 3, "x": 100, "y": 120, "width": 18, "height": 24, "confidence": 0.84},
            {"class": "ball", "class_id": 2, "x": 180, "y": 210, "width": 16, "height": 16, "confidence": 0.78},
        ]
    }
    dets = parse_predictions(payload, (360, 640, 3), DetectorConfig())
    people = person_detections(dets, 0.7)
    balls = ball_detections(dets)
    nums = number_detections(dets, min_confidence=0.25)

    assert len(people) == 2
    assert len(balls) == 1
    assert len(nums) == 1
    assert nums.data["role"][0] == "number"

    # Unambiguous IoS match links number box cleanly to player 0
    matched = match_numbers_to_players_ios(
        [(float(nums.xyxy[0][0]), float(nums.xyxy[0][1]), float(nums.xyxy[0][2]), float(nums.xyxy[0][3]), 0.84)],
        people.xyxy.astype(np.float64),
    )
    assert list(matched.keys()) == [0]

    # Ambiguous overlap (two players both containing >= 60% of the same number box) must be rejected
    overlapping_players = np.array([[70.0, 80.0, 130.0, 220.0], [80.0, 80.0, 140.0, 220.0]], dtype=np.float64)
    ambiguous = match_numbers_to_players_ios([(91.0, 108.0, 109.0, 132.0, 0.84)], overlapping_players)
    assert ambiguous == {}


def test_track_jersey_resolver_prioritizes_tight_number_boxes() -> None:
    from futsal.reid_boundary import TrackJerseyResolver

    # Build a synthetic frame where the torso is mostly dark (~25) EXCEPT a bright sharp number patch (~220)
    frame = np.full((300, 400, 3), 20, dtype=np.uint8)
    checker_torso = ((np.indices((140, 60)).sum(axis=0)) % 2).astype(np.uint8)
    frame[80:220, 100:160] = (checker_torso * 30 + 10)[:, :, None]
    checker_num = ((np.indices((26, 20)).sum(axis=0)) % 2).astype(np.uint8)
    frame[105:131, 120:140] = (checker_num * 50 + 195)[:, :, None]

    class _StrictTightOCR:
        def read_number_with_confidence(self, crop: np.ndarray) -> tuple[int | None, float]:
            # Tight padded number crop mean is ~90 vs whole torso mean ~45
            if float(crop.mean()) > 70.0:
                return 13, 0.92
            return None, 0.15

    resolver = TrackJerseyResolver(
        ocr=_StrictTightOCR(),
        top_k=4,
        min_frame_gap=4,
        min_votes=2,
        use_clahe=False,
        query_shorts_fallback=False,
    )
    rows = [
        {"frame_index": 0, "segment_id": 0, "track_id": 1, "team": "team_a", "role": "player", "x1": 100, "y1": 80, "x2": 160, "y2": 220},
    ]
    nboxes = [{"x1": 120.0, "y1": 105.0, "x2": 140.0, "y2": 131.0, "confidence": 0.85}]
    for fi in (0, 5, 10):
        rows[0]["frame_index"] = fi
        resolver.collect_frame(frame, rows, fi, number_boxes=nboxes)

    assigned = resolver.resolve()
    assert (0, 1) in assigned
    assert assigned[(0, 1)][1] == 13
    assert (0, 1) in resolver.number_box_resolved_tracks


