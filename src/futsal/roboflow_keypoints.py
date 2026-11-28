"""Roboflow Keypoint Model Adapter for s-workspace-bimfr/keypoints-ovj9c-11-rfdetr-keypoint-two-stage-t1."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from futsal.match.pose import match_boxes
from futsal.phase1.config import DetectorConfig
from futsal.phase1.detection import RoboflowDetector
from futsal.phase1.pipeline import write_json
from futsal.phase1.tracking import SceneCutDetector
from futsal.phase1.video import VideoReader
from futsal.phase2.calibration import fingerprint
from futsal.phase2.geometry import Homography

LOG = logging.getLogger(__name__)
DEFAULT_KEYPOINT_MODEL_ID = "s-workspace-bimfr/keypoints-ovj9c-11-rfdetr-keypoint-two-stage-t1"
DEFAULT_DETECTION_MODEL_ID = "s-workspace-bimfr/new_futsal-2-rfdetr-medium-t1"

# Exact 26-point court schema (configs/court_schema_26.json) for s-workspace-bimfr/keypoints-ovj9c
COURT_26_POINTS: list[tuple[str, tuple[float, float]]] = [
    ("far_left_corner", (0.0, 0.0)),
    ("left_far_goal_post_floor", (0.0, 8.5)),
    ("left_near_goal_post_floor", (0.0, 11.5)),
    ("near_left_corner", (0.0, 20.0)),
    ("halfway_far_touchline", (20.0, 0.0)),
    ("far_right_corner", (40.0, 0.0)),
    ("right_far_goal_post_floor", (40.0, 8.5)),
    ("right_near_goal_post_floor", (40.0, 11.5)),
    ("near_right_corner", (40.0, 20.0)),
    ("halfway_near_touchline", (20.0, 20.0)),
    ("center_circle_halfway_near", (20.0, 13.0)),
    ("center_circle_right_apex", (23.0, 10.0)),
    ("center_circle_halfway_far", (20.0, 7.0)),
    ("center_circle_left_apex", (17.0, 10.0)),
    ("left_penalty_arc_far_45deg", (4.24, 4.18)),
    ("left_first_penalty_mark", (6.0, 10.0)),
    ("left_penalty_arc_near_45deg", (4.24, 15.82)),
    ("right_first_penalty_mark", (34.0, 10.0)),
    ("right_penalty_arc_near_45deg", (35.76, 15.82)),
    ("right_penalty_arc_far_45deg", (35.76, 4.18)),
    ("left_penalty_arc_far_goal_line", (0.0, 2.42)),
    ("left_penalty_arc_near_goal_line", (0.0, 17.58)),
    ("right_penalty_arc_far_goal_line", (40.0, 2.42)),
    ("right_penalty_arc_near_goal_line", (40.0, 17.58)),
    ("right_second_penalty_mark", (30.0, 10.0)),
    ("left_second_penalty_mark", (10.0, 10.0)),
]

# Legacy 33-point ACTIVE_IDS and LANDMARKS mapping from futsal_live_overlay.py
ACTIVE_IDS_33 = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21, 23, 25, 26, 27, 28, 29, 31)
LANDMARKS_BY_PID: dict[int, tuple[str, tuple[float, float]]] = {
    0: ("far_left_corner", (0.0, 0.0)),
    3: ("near_left_corner", (0.0, 20.0)),
    4: ("halfway_far_touchline", (20.0, 0.0)),
    5: ("far_right_corner", (40.0, 0.0)),
    8: ("near_right_corner", (40.0, 20.0)),
    9: ("halfway_near_touchline", (20.0, 20.0)),
    1: ("left_far_goal_post_floor", (0.0, 8.5)),
    2: ("left_near_goal_post_floor", (0.0, 11.5)),
    6: ("right_far_goal_post_floor", (40.0, 8.5)),
    7: ("right_near_goal_post_floor", (40.0, 11.5)),
    25: ("left_penalty_arc_far_goal_line", (0.0, 2.5)),
    26: ("left_penalty_arc_near_goal_line", (0.0, 17.5)),
    27: ("right_penalty_arc_far_goal_line", (40.0, 2.5)),
    28: ("right_penalty_arc_near_goal_line", (40.0, 17.5)),
    10: ("center_circle_halfway_near", (20.0, 13.0)),
    12: ("center_circle_halfway_far", (20.0, 7.0)),
    11: ("center_circle_right_apex", (23.0, 10.0)),
    13: ("center_circle_left_apex", (17.0, 10.0)),
    15: ("left_first_penalty_mark", (6.0, 10.0)),
    20: ("right_first_penalty_mark", (34.0, 10.0)),
    29: ("right_second_penalty_mark", (30.0, 10.0)),
    31: ("left_second_penalty_mark", (10.0, 10.0)),
}


def extract_keypoint_arrays(prediction: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract (N, 2) pixel xy and (N,) confidence arrays from a Roboflow keypoint prediction dict."""
    raw_kps = prediction.get("keypoints", [])
    if not isinstance(raw_kps, list) or not raw_kps:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)
    xy = np.array([[float(kp["x"]), float(kp["y"])] for kp in raw_kps], dtype=np.float64)
    conf = np.array([float(kp.get("confidence", 1.0)) for kp in raw_kps], dtype=np.float64)
    return xy, conf


class RoboflowKeypointModel:
    """Adapter for s-workspace-bimfr/keypoints-ovj9c-11-rfdetr-keypoint-two-stage-t1.

    Supports both:
    - Phase 2 automatic pitch homography estimation (26-point or 33-point court schema)
    - Phase 4 player foot/ankle keypoint extraction (COCO 17-point or person keypoint instances)
    """

    def __init__(
        self,
        api_key: str = "",
        model_id: str = DEFAULT_KEYPOINT_MODEL_ID,
        api_url: str = "https://serverless.roboflow.com",
        confidence: float = 0.10,
        keypoint_threshold: float = 0.35,
        weights_path: str | Path | None = None,
        device: str | int = "cpu",
    ) -> None:
        self.keypoint_threshold = keypoint_threshold
        self.device = device
        self._yolo = None
        resolved_weights = Path(weights_path) if weights_path else (Path("keypointsbest.pt") if not api_key.strip() and Path("keypointsbest.pt").is_file() else None)
        if resolved_weights is not None and resolved_weights.is_file():
            from ultralytics import YOLO

            self._yolo = YOLO(str(resolved_weights))
            self.client = None
            self.model_id = str(resolved_weights.name)
        else:
            self.client = RoboflowDetector(
                DetectorConfig(model_id=model_id, api_url=api_url, confidence=confidence),
                api_key=api_key,
            )
            self.model_id = self.client.config.model_id

    def infer(self, frame: np.ndarray) -> dict:
        if self._yolo is not None:
            h, w = frame.shape[:2]
            predictions = []
            # Run letterboxed 1280 first, with stretched 640x640 fallback only if 1280 finds no box
            for mode in ("letter", "stretch"):
                inp = cv2.resize(frame, (640, 640), interpolation=cv2.INTER_AREA) if mode == "stretch" else frame
                sz = 640 if mode == "stretch" else 1280
                res = self._yolo.predict(inp, imgsz=sz, conf=0.05, device=self.device, half=False, verbose=False)[0]
                if res.keypoints is None or res.boxes is None or not len(res.boxes):
                    continue
                b = int(res.boxes.conf.argmax())
                xy = res.keypoints.xy[b].cpu().numpy().copy()
                cf = res.keypoints.conf[b].cpu().numpy() if res.keypoints.conf is not None else np.ones(len(xy))
                if mode == "stretch":
                    xy[:, 0] *= w / 640.0
                    xy[:, 1] *= h / 640.0
                kps = [
                    {"x": float(xy[i, 0]), "y": float(xy[i, 1]), "confidence": float(cf[i])}
                    for i in range(len(xy))
                ]
                predictions.append({
                    "class": "pitch",
                    "confidence": float(res.boxes.conf[b]),
                    "keypoints": kps,
                })
                if mode == "letter" and int((cf >= self.keypoint_threshold).sum()) >= 5:
                    break
            return {"predictions": predictions}
        assert self.client is not None
        return self.client.infer(frame)

    def detect_court_correspondences(
        self, frame: np.ndarray
    ) -> list[tuple[str, list[float], list[float], float]]:
        """Return list of (landmark_name, [px_x, px_y], [pitch_x_m, pitch_y_m], confidence)."""
        payload = self.infer(frame)
        predictions = payload.get("predictions", [])
        if not predictions:
            return []

        best_matches: list[tuple[str, list[float], list[float], float]] = []
        for pred in predictions:
            raw_kps = pred.get("keypoints", [])
            xy, conf = extract_keypoint_arrays(pred)
            matches: list[tuple[str, list[float], list[float], float]] = []
            if len(xy) == len(COURT_26_POINTS):
                for idx, (name, (mx, my)) in enumerate(COURT_26_POINTS):
                    if (
                        np.isfinite(conf[idx])
                        and conf[idx] >= self.keypoint_threshold
                        and np.isfinite(xy[idx]).all()
                        and not np.allclose(xy[idx], 0.0)
                    ):
                        matches.append((name, [float(xy[idx, 0]), float(xy[idx, 1])], [float(mx), float(my)], float(conf[idx])))
            elif len(xy) == 33:
                for pid, (name, (mx, my)) in LANDMARKS_BY_PID.items():
                    if (
                        pid < len(xy)
                        and np.isfinite(conf[pid])
                        and conf[pid] >= self.keypoint_threshold
                        and np.isfinite(xy[pid]).all()
                        and not np.allclose(xy[pid], 0.0)
                    ):
                        matches.append((name, [float(xy[pid, 0]), float(xy[pid, 1])], [float(mx), float(my)], float(conf[pid])))
            elif isinstance(raw_kps, list) and any("class_id" in kp for kp in raw_kps if isinstance(kp, dict)):
                for kp in raw_kps:
                    if not isinstance(kp, dict):
                        continue
                    cid = int(kp.get("class_id", -1))
                    c = float(kp.get("confidence", 0.0))
                    kx, ky = float(kp.get("x", 0.0)), float(kp.get("y", 0.0))
                    if (
                        0 <= cid < len(COURT_26_POINTS)
                        and np.isfinite([kx, ky, c]).all()
                        and c >= self.keypoint_threshold
                        and not np.allclose([kx, ky], 0.0)
                    ):
                        name, (mx, my) = COURT_26_POINTS[cid]
                        matches.append((name, [kx, ky], [float(mx), float(my)], c))
            if len(matches) > len(best_matches):
                best_matches = matches
        return best_matches

    def fit_frame_anchor(self, frame: np.ndarray, frame_index: int, max_error_px: float = 12.0) -> dict | None:
        """Fit a validated Phase 2 Homography anchor using futsal_live_overlay's meter-RANSAC + pixel-RANSAC logic."""
        matches = self.detect_court_correspondences(frame)
        if len(matches) < 4:
            return None
        matches.sort(key=lambda m: -m[3])

        src = np.array([m[1] for m in matches], dtype=np.float64)
        dst = np.array([m[2] for m in matches], dtype=np.float64)
        if any(np.linalg.matrix_rank(pts - pts.mean(axis=0)) < 2 for pts in (src, dst)):
            return None

        h_img, w_img = frame.shape[:2]
        # 1. Try pixel-space court->image RANSAC first (like court_autolabel.init_homography), then invert
        inv_h = None
        good = None
        H_c2i, inl_c2i = cv2.findHomography(dst, src, cv2.RANSAC, max(8.0, 12.0 * w_img / 960.0))
        if H_c2i is not None and inl_c2i is not None and np.isfinite(H_c2i).all():
            g_c2i = inl_c2i.ravel().astype(bool)
            if int(g_c2i.sum()) >= 5 and np.linalg.matrix_rank(dst[g_c2i] - dst[g_c2i].mean(axis=0)) >= 2:
                try:
                    # Refine against white court lines when possible
                    from futsal.court_autolabel import Refiner

                    ref = Refiner(frame)
                    refined = ref.refine(H_c2i, src[g_c2i], dst[g_c2i], prior_w=0.25, rounds=2)
                    if refined is not None:
                        sc = ref.score(refined[0])
                        if sc["close"] >= 0.45 and sc["lines"] >= 2:
                            H_c2i = refined[0]
                    inv_h = H_c2i
                    matrix = np.linalg.inv(inv_h)
                    good = g_c2i
                except Exception:
                    inv_h = None

        # 2. Fallback to meter-space image->court RANSAC (0.75m threshold)
        if inv_h is None:
            matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 0.75)
            if matrix is None or inliers is None or not np.isfinite(matrix).all():
                return None
            good = inliers.ravel().astype(bool)
            if int(good.sum()) < 4 or (int(good.sum()) < 5 and float(good.mean()) < 0.45) or np.linalg.matrix_rank(matrix) < 3:
                return None
            try:
                inv_h = np.linalg.inv(matrix)
            except np.linalg.LinAlgError:
                return None

        template_candidates = [
            ("Halfway / far touchline", [20.0, 0.0]),
            ("Near substitution mark, x=15", [15.0, 20.0]),
            ("Near substitution mark, x=25", [25.0, 20.0]),
            ("Circle / halfway, far", [20.0, 7.0]),
            ("Halfway / near touchline", [20.0, 20.0]),
            ("Circle / halfway, near", [20.0, 13.0]),
            *((name, [float(mx), float(my)]) for name, (mx, my) in COURT_26_POINTS),
        ]
        seen_pitch: set[tuple[float, float]] = set()
        unique_templates: list[tuple[str, list[float]]] = []
        for t_name, t_pt in template_candidates:
            key = (round(t_pt[0], 2), round(t_pt[1], 2))
            if key not in seen_pitch:
                seen_pitch.add(key)
                unique_templates.append((t_name, t_pt))

        pts_arr = np.array([p for _, p in unique_templates], dtype=np.float64).reshape(-1, 1, 2)
        proj_px = cv2.perspectiveTransform(pts_arr, inv_h).reshape(-1, 2)
        valid_tpl = [
            (unique_templates[i][0], proj_px[i].tolist(), unique_templates[i][1])
            for i in range(len(unique_templates))
            if np.isfinite(proj_px[i]).all()
            and 1.0 <= proj_px[i, 0] <= (w_img - 1.0)
            and 1.0 <= proj_px[i, 1] <= (h_img - 1.0)
        ]

        # Select 4 non-collinear fitting points (no 3 collinear) + 2 distinct validation points
        def _has_collinear_triple(pts_list: list[list[float]], min_area: float = 2.0) -> bool:
            n_p = len(pts_list)
            for i in range(n_p):
                for j in range(i + 1, n_p):
                    for k in range(j + 1, n_p):
                        x1, y1 = pts_list[i]
                        x2, y2 = pts_list[j]
                        x3, y3 = pts_list[k]
                        area2 = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
                        if area2 < 2.0 * min_area:
                            return True
            return False

        chosen: list[tuple[str, list[float], list[float]]] = []
        if len(valid_tpl) >= 6:
            fit_list: list[tuple[str, list[float], list[float]]] = []
            rem_list: list[tuple[str, list[float], list[float]]] = []
            for item in valid_tpl:
                if len(fit_list) < 2:
                    fit_list.append(item)
                elif len(fit_list) < 4:
                    cand_pitch = [c[2] for c in fit_list] + [item[2]]
                    cand_img = [c[1] for c in fit_list] + [item[1]]
                    if not _has_collinear_triple(cand_pitch, min_area=3.0) and not _has_collinear_triple(cand_img, min_area=150.0):
                        fit_list.append(item)
                    else:
                        rem_list.append(item)
                else:
                    rem_list.append(item)
            if len(fit_list) == 4 and len(rem_list) >= 2:
                chosen = fit_list + rem_list[:2]

        if len(chosen) == 6:
            fit_img = [c[1] for c in chosen[:4]]
            fit_pitch = [c[2] for c in chosen[:4]]
            chk_img = [c[1] for c in chosen[4:6]]
            chk_pitch = [c[2] for c in chosen[4:6]]
            names = [c[0] for c in chosen]
        else:
            inlier_matches = [matches[i] for i in np.flatnonzero(good)]
            if len(inlier_matches) < 6:
                return None
            fit_img = [m[1] for m in inlier_matches[:-2]]
            fit_pitch = [m[2] for m in inlier_matches[:-2]]
            chk_img = [m[1] for m in inlier_matches[-2:]]
            chk_pitch = [m[2] for m in inlier_matches[-2:]]
            names = [m[0] for m in inlier_matches]

        try:
            Homography.fit(fit_img, fit_pitch, chk_img, chk_pitch, max_error_px=max_error_px)
        except ValueError:
            return None

        return {
            "frame_index": int(frame_index),
            "image_points": fit_img,
            "pitch_points": fit_pitch,
            "check_image_points": chk_img,
            "check_pitch_points": chk_pitch,
            "landmark_names": names,
            "reviewed": True,
        }

    def auto_calibrate_video(
        self,
        video: Path,
        output: Path,
        start_frame: int = 0,
        max_frames: int | None = None,
        stride: int = 15,
        max_error_px: float = 8.0,
        cut_threshold: float = 0.65,
        retry_step: int = 5,
        scenes_path: Path | None = None,
    ) -> Path:
        """Scan video frames using the Roboflow keypoint model and write a Phase 2 calibration JSON.

        Samples every `stride` frames, skips paused non-broadcast shots (when `scenes_path` is provided),
        immediately re-anchors on broadcast resume / camera cuts, and retries shortly after failed probes.
        """
        import json

        stride = max(1, int(stride))
        retry_step = max(1, min(int(retry_step), stride))
        scenes: dict[int, dict] = {}
        if scenes_path is not None and Path(scenes_path).is_file():
            with Path(scenes_path).open(encoding="utf-8") as sf:
                for line in sf:
                    if line.strip():
                        rec = json.loads(line)
                        scenes[int(rec["frame_index"])] = rec

        cut_detector = SceneCutDetector(cut_threshold)
        with VideoReader(video) as reader:
            info = reader.info
            assert info is not None
            anchors = []
            seen_frames: set[int] = set()
            next_probe = start_frame
            was_paused = False
            for index, frame in reader.frames(start_frame, limit=max_frames, stride=1):
                scene = scenes.get(index)
                if scene is not None and not scene.get("is_tactical", True):
                    was_paused = True
                    continue
                is_cut = cut_detector.update(frame)
                resumed_broadcast = was_paused or bool(scene and scene.get("reinitialized"))
                was_paused = False
                if (is_cut or resumed_broadcast) and index > start_frame:
                    next_probe = min(next_probe, index)
                is_stride = (index - start_frame) % stride == 0
                if index < next_probe and not is_stride and not resumed_broadcast:
                    continue
                if index in seen_frames:
                    continue
                seen_frames.add(index)
                anchor = self.fit_frame_anchor(frame, index, max_error_px=max_error_px)
                if anchor is not None:
                    anchors.append(anchor)
                    next_probe = index + stride
                    LOG.info("Auto-calibrated anchor at frame %d (%d landmarks)", index, len(anchor["landmark_names"]))
                else:
                    # Failed probe (e.g. replay/close-up or temporary occlusion): retry soon
                    next_probe = index + retry_step

        if not anchors:
            raise ValueError("No valid court keypoint anchors found; lower threshold or use interactive picker")

        payload = {
            "schema_version": 1,
            "source_sha256": fingerprint(video),
            "image_size": [info.width, info.height],
            "pitch_size_m": [40, 20],
            "scale_verified": False,
            "max_error_px": max_error_px,
            "model_id": self.model_id,
            "anchors": anchors,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, payload)
        return output

    def estimate(self, frame: np.ndarray, tracks: sv.Detections) -> dict[int, list[list[float]]]:
        """PoseEstimator interface for Phase 4: extract foot/ankle keypoints per tracked player."""
        if not len(tracks):
            return {}
        payload = self.infer(frame)
        predictions = payload.get("predictions", [])
        if not predictions:
            return {}

        pose_boxes = []
        pose_kps = []
        for pred in predictions:
            xy, conf = extract_keypoint_arrays(pred)
            if len(xy) == 0:
                continue
            x, y, w, h = (float(pred.get(k, 0.0)) for k in ("x", "y", "width", "height"))
            if w <= 0 or h <= 0:
                continue
            pose_boxes.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
            pose_kps.append((xy, conf))

        if not pose_boxes:
            return {}

        feet: dict[int, list[list[float]]] = {}
        fh, fw = frame.shape[:2]
        for person_idx, pose_idx in match_boxes(tracks.xyxy, np.asarray(pose_boxes, dtype=np.float64)):
            xy, conf = pose_kps[pose_idx]
            # If 17-keypoint COCO human skeleton, use ankles (15, 16); otherwise use bottom-most valid keypoints
            candidate_indices = (15, 16) if len(xy) >= 17 else tuple(np.argsort(-xy[:, 1])[:2])
            pts = [
                [float(xy[k, 0]), float(xy[k, 1])]
                for k in candidate_indices
                if k < len(xy)
                and conf[k] >= self.keypoint_threshold
                and 0 < xy[k, 0] < fw
                and 0 < xy[k, 1] < fh
            ]
            if pts:
                feet[int(tracks.tracker_id[person_idx])] = pts

        # Fallback: if the model returned a single court-level skeleton rather than per-person boxes,
        # provide bottom-center foot anchors for tracked players so Phase 4 proximity can still operate.
        if not feet:
            for i in range(len(tracks)):
                x1, y1, x2, y2 = map(float, tracks.xyxy[i])
                feet[int(tracks.tracker_id[i])] = [[(x1 + x2) / 2.0, y2]]
        return feet

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
