"""Epic 1: Broadcast Scene Management (`BroadcastSceneManager`).

Detects camera switches, replays, close-ups, and zoomed-in shots using:
1. Hard cut detection (`scenedetect.ContentDetector` when installed + HSV-luma delta + histogram Bhattacharyya)
2. Self-calibrated 2-zone spatial broadcast reference (upper stands/boards vs. lower playing court)
3. Court dominance ratio + player bounding-box scale gating (median & max box height)

Safely pauses detection, ByteTrack, homography optical flow, and movement integrators during
non-broadcast shots, and cleanly re-initializes engines (`reset()`) when the tactical wide
broadcast camera returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

import cv2
import numpy as np


class ResettableEngine(Protocol):
    def reset(self) -> Any:
        ...


@dataclass(frozen=True)
class SceneDecision:
    """Per-frame classification output from `BroadcastSceneManager`."""

    frame_index: int
    scene_label: str          # "Tactical Wide Angle" | "Replay/Close-up"
    is_tactical: bool
    is_hard_cut: bool
    reinitialized: bool
    segment_id: int
    court_ratio: float
    median_box_height_ratio: float
    content_delta: float
    reference_distance: float = 0.0
    detector_skipped: bool = False


class BroadcastSceneManager:
    """Detects broadcast camera cuts, zooms, and replays; gates detection & tracking.

    Two-stage usage inside pipelines:
    - Call `pre_check(frame_bgr, frame_index)` BEFORE running object detection: if the frame
      visually fails the broadcast camera layout (or lies inside a paused zoomed shot with no
      new cut), detection is skipped completely (`detector_skipped=True`, zero GPU/API waste).
    - Otherwise run object detection and call `update(frame_bgr, frame_index, boxes_xyxy=...)`
      to verify player scale and manage tactical segment transitions / engine resets.
    """

    TACTICAL_LABEL = "Tactical Wide Angle"
    NON_TACTICAL_LABEL = "Replay/Close-up"

    def __init__(
        self,
        min_court_ratio: float = 0.28,
        max_box_height_ratio: float = 0.26,
        max_single_box_height_ratio: float = 0.42,
        cut_threshold: float = 27.0,
        hist_cut_threshold: float = 0.45,
        max_ref_distance: float = 0.45,
        confirm_tactical_frames: int = 2,
        zoom_probe_stride: int = 15,
        engines_to_reset: list[ResettableEngine | Callable[[], Any]] | None = None,
    ) -> None:
        self.min_court_ratio = float(min_court_ratio)
        self.max_box_height_ratio = float(max_box_height_ratio)
        self.max_single_box_height_ratio = float(max_single_box_height_ratio)
        self.cut_threshold = float(cut_threshold)
        self.hist_cut_threshold = float(hist_cut_threshold)
        self.max_ref_distance = float(max_ref_distance)
        self.confirm_tactical_frames = max(1, int(confirm_tactical_frames))
        self.zoom_probe_stride = max(1, int(zoom_probe_stride))
        self.engines_to_reset = list(engines_to_reset or [])

        self.segment_id: int = 0
        self.in_tactical: bool = True
        self._tactical_streak: int = 0
        self._shot_zoomed: bool = False
        self._last_zoom_probe: int = -999
        self._prev_hsv_small: np.ndarray | None = None
        self._prev_hist: np.ndarray | None = None
        self._ref_upper_hist: np.ndarray | None = None
        self._ref_lower_hist: np.ndarray | None = None
        self._cached_precheck: tuple[int, float, bool, float, float] | None = None
        self._scenedetect_detector = self._init_scenedetect()

    def _init_scenedetect(self) -> Any:
        try:
            from scenedetect.detectors import ContentDetector

            return ContentDetector(threshold=self.cut_threshold)
        except Exception:
            return None

    def register_engine(self, engine: ResettableEngine | Callable[[], Any]) -> None:
        """Register a stateful engine (tracker, homography, movement) to reset upon tactical re-entry."""
        self.engines_to_reset.append(engine)

    def _trigger_resets(self) -> None:
        for eng in self.engines_to_reset:
            if hasattr(eng, "reset") and callable(eng.reset):
                eng.reset()
            elif callable(eng):
                eng()

    @staticmethod
    def _zone_histograms(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute normalized 2-zone HSV histograms: upper stands/boards (0..24%) & lower court (30..92%)."""
        h = frame_bgr.shape[0]
        upper = cv2.resize(frame_bgr[: max(1, int(0.24 * h)), :], (128, 32), interpolation=cv2.INTER_AREA)
        lower = cv2.resize(
            frame_bgr[int(0.30 * h) : max(int(0.30 * h) + 1, int(0.92 * h)), :],
            (128, 64),
            interpolation=cv2.INTER_AREA,
        )
        uh = cv2.calcHist([cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [12, 6, 4], [0, 180, 0, 256, 0, 256])
        lh = cv2.calcHist([cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [12, 6, 4], [0, 180, 0, 256, 0, 256])
        uh /= max(float(uh.sum()), 1.0)
        lh /= max(float(lh.sum()), 1.0)
        return uh.astype(np.float32), lh.astype(np.float32)

    def calibrate_reference(self, tactical_frames: list[np.ndarray]) -> bool:
        """Learn the broadcast camera's 2-zone spatial appearance reference from verified wide frames."""
        if not tactical_frames:
            return False
        u_hists, l_hists = [], []
        for frame in tactical_frames[:24]:
            if frame is None or frame.size == 0:
                continue
            uh, lh = self._zone_histograms(frame)
            u_hists.append(uh)
            l_hists.append(lh)
        if not u_hists:
            return False
        self._ref_upper_hist = np.mean(u_hists, axis=0).astype(np.float32)
        self._ref_lower_hist = np.mean(l_hists, axis=0).astype(np.float32)
        self._ref_upper_hist /= max(float(self._ref_upper_hist.sum()), 1.0)
        self._ref_lower_hist /= max(float(self._ref_lower_hist.sum()), 1.0)
        return True

    def compute_reference_distance(self, frame_bgr: np.ndarray) -> float:
        """Weighted Bhattacharyya distance against the calibrated broadcast camera layout (0 if uncalibrated)."""
        if self._ref_upper_hist is None or self._ref_lower_hist is None or frame_bgr is None or frame_bgr.size == 0:
            return 0.0
        uh, lh = self._zone_histograms(frame_bgr)
        du = float(cv2.compareHist(self._ref_upper_hist, uh, cv2.HISTCMP_BHATTACHARYYA))
        dl = float(cv2.compareHist(self._ref_lower_hist, lh, cv2.HISTCMP_BHATTACHARYYA))
        return 0.65 * du + 0.35 * dl

    @staticmethod
    def compute_court_ratio(frame_bgr: np.ndarray) -> float:
        """Compute fraction of pixels in the lower 75% of the frame matching futsal court colors."""
        if frame_bgr is None or frame_bgr.size == 0:
            return 0.0
        h = frame_bgr.shape[0]
        roi = frame_bgr[int(0.25 * h) :, :]
        small = cv2.resize(roi, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        # Blue futsal court (H: 90..130) OR green/parquet futsal court (H: 15..85)
        blue_mask = cv2.inRange(hsv, (90, 45, 50), (132, 255, 255))
        green_wood_mask = cv2.inRange(hsv, (15, 35, 50), (85, 255, 255))
        combined = cv2.bitwise_or(blue_mask, green_wood_mask)
        return float(np.count_nonzero(combined)) / float(combined.size)

    @staticmethod
    def compute_box_height_ratios(
        boxes_xyxy: np.ndarray | list[list[float]] | None,
        frame_height: int,
    ) -> tuple[float, float]:
        """Return `(median_box_height_ratio, max_box_height_ratio)` relative to `frame_height`."""
        if boxes_xyxy is None or frame_height <= 0:
            return 0.0, 0.0
        arr = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        if len(arr) == 0:
            return 0.0, 0.0
        heights = np.clip(arr[:, 3] - arr[:, 1], 0.0, float(frame_height))
        return float(np.median(heights) / float(frame_height)), float(np.max(heights) / float(frame_height))

    @staticmethod
    def compute_median_box_height_ratio(
        boxes_xyxy: np.ndarray | list[list[float]] | None,
        frame_height: int,
    ) -> float:
        """Compute median bounding-box height as a fraction of `frame_height`."""
        med, _ = BroadcastSceneManager.compute_box_height_ratios(boxes_xyxy, frame_height)
        return med

    def _compute_content_delta(self, frame_bgr: np.ndarray, frame_index: int) -> tuple[float, bool]:
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv_u8 = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hsv = hsv_u8.astype(np.float32)
        delta = 0.0
        if self._prev_hsv_small is not None:
            delta = float(np.mean(np.abs(hsv - self._prev_hsv_small)))
        self._prev_hsv_small = hsv

        hist = cv2.calcHist([hsv_u8], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
        hist /= max(float(hist.sum()), 1.0)
        bhatt = (
            float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            if self._prev_hist is not None
            else 0.0
        )
        self._prev_hist = hist

        is_cut = (delta >= self.cut_threshold) or (bhatt >= self.hist_cut_threshold)
        if self._scenedetect_detector is not None:
            try:
                cuts = self._scenedetect_detector.process_frame(frame_index, small)
                if cuts:
                    is_cut = True
            except Exception:
                pass
        return delta, is_cut

    def _analyze_frame_visuals(self, frame_bgr: np.ndarray, frame_index: int) -> tuple[float, bool, float, float]:
        if self._cached_precheck is not None and self._cached_precheck[0] == int(frame_index):
            _, delta, is_cut, court_ratio, ref_dist = self._cached_precheck
            return delta, is_cut, court_ratio, ref_dist
        delta, is_cut = self._compute_content_delta(frame_bgr, frame_index)
        court_ratio = self.compute_court_ratio(frame_bgr)
        ref_dist = self.compute_reference_distance(frame_bgr)
        self._cached_precheck = (int(frame_index), delta, is_cut, court_ratio, ref_dist)
        return delta, is_cut, court_ratio, ref_dist

    def pre_check(self, frame_bgr: np.ndarray, frame_index: int) -> tuple[bool, SceneDecision | None]:
        """Fast zero-ML check BEFORE detection.

        Returns `(True, None)` when the caller should run detection and follow up with `update(...)`,
        or `(False, SceneDecision)` when detection & tracking must be skipped for this frame.
        """
        delta, is_cut, court_ratio, ref_dist = self._analyze_frame_visuals(frame_bgr, frame_index)
        if is_cut:
            self._shot_zoomed = False

        visual_tactical = (court_ratio >= self.min_court_ratio) and (ref_dist <= self.max_ref_distance)
        if not visual_tactical:
            self.in_tactical = False
            self._tactical_streak = 0
            self._shot_zoomed = False
            self._cached_precheck = None
            return False, SceneDecision(
                frame_index=int(frame_index),
                scene_label=self.NON_TACTICAL_LABEL,
                is_tactical=False,
                is_hard_cut=bool(is_cut),
                reinitialized=False,
                segment_id=int(self.segment_id),
                court_ratio=round(court_ratio, 4),
                median_box_height_ratio=0.0,
                content_delta=round(delta, 3),
                reference_distance=round(ref_dist, 4),
                detector_skipped=True,
            )

        # Inside a zoomed-in shot with no new camera cut: skip detection until next periodic zoom-out probe
        if self._shot_zoomed and not is_cut and (frame_index - self._last_zoom_probe) < self.zoom_probe_stride:
            self.in_tactical = False
            self._tactical_streak = 0
            self._cached_precheck = None
            return False, SceneDecision(
                frame_index=int(frame_index),
                scene_label=self.NON_TACTICAL_LABEL,
                is_tactical=False,
                is_hard_cut=False,
                reinitialized=False,
                segment_id=int(self.segment_id),
                court_ratio=round(court_ratio, 4),
                median_box_height_ratio=0.0,
                content_delta=round(delta, 3),
                reference_distance=round(ref_dist, 4),
                detector_skipped=True,
            )

        return True, None

    def update(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        boxes_xyxy: np.ndarray | list[list[float]] | None = None,
    ) -> SceneDecision:
        """Classify `frame_bgr` (using visual cues + player box scale) and pause or reset engines on transitions."""
        h = frame_bgr.shape[0] if frame_bgr is not None and frame_bgr.size else 1080
        delta, is_cut, court_ratio, ref_dist = self._analyze_frame_visuals(frame_bgr, frame_index)
        self._cached_precheck = None

        med_h_ratio, max_h_ratio = self.compute_box_height_ratios(boxes_xyxy, h)
        scale_ok = (med_h_ratio == 0.0 or med_h_ratio <= self.max_box_height_ratio) and (
            max_h_ratio == 0.0 or max_h_ratio <= self.max_single_box_height_ratio
        )
        visual_ok = (court_ratio >= self.min_court_ratio) and (ref_dist <= self.max_ref_distance)
        raw_tactical = visual_ok and scale_ok

        reinitialized = False
        if not raw_tactical:
            self.in_tactical = False
            self._tactical_streak = 0
            if visual_ok and not scale_ok:
                self._shot_zoomed = True
                self._last_zoom_probe = int(frame_index)
            else:
                self._shot_zoomed = False
        else:
            self._shot_zoomed = False
            self._tactical_streak += 1
            if not self.in_tactical and self._tactical_streak >= self.confirm_tactical_frames:
                self.in_tactical = True
                self.segment_id += 1
                self._trigger_resets()
                reinitialized = True
            elif self.in_tactical and is_cut:
                self.segment_id += 1
                self._trigger_resets()
                reinitialized = True

        label = self.TACTICAL_LABEL if self.in_tactical else self.NON_TACTICAL_LABEL
        return SceneDecision(
            frame_index=int(frame_index),
            scene_label=label,
            is_tactical=bool(self.in_tactical),
            is_hard_cut=bool(is_cut),
            reinitialized=bool(reinitialized),
            segment_id=int(self.segment_id),
            court_ratio=round(court_ratio, 4),
            median_box_height_ratio=round(med_h_ratio, 4),
            content_delta=round(delta, 3),
            reference_distance=round(ref_dist, 4),
            detector_skipped=False,
        )
