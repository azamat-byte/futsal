"""Epics 2 & 3: Rolling Substitutions Re-ID (`PlayerIdentityManager`) & In-Play Boundary Filtering (`InPlayBoundaryFilter`).

Epic 2 (`PlayerIdentityManager`):
- Stitches broken ByteTrack `tracker_id` trajectories across rolling futsal substitutions and camera re-entries.
- Combines lightweight VLM OCR (`SmolVLM` / `Qwen2-VL`) upon track entry with a SigLIP Visual Memory Bank
  (cosine similarity over L2-normalized embeddings) to map temporary `tracker_id`s back to a persistent
  `(team, jersey_number)` profile.
- Enforces same-frame team mutual exclusion so two simultaneously visible teammates cannot claim the same identity.

Epic 3 (`InPlayBoundaryFilter`):
- Projects each detection's bottom-center foot coordinate `(0.5 * (x1 + x2), y2)` through the 3x3 homography matrix
  `H_img_to_pitch` onto the 40x20m FIFA futsal court.
- Flags players stepping into the touchline substitution zones (`X in [10m, 15m]` or `[25m, 30m]`) or outside the
  playing court boundary (team benches / run-off area) with `is_active = False`.
- Integrates with `MovementEngine` and `SpatialEngine` so inactive players are excluded from Voronoi Pitch Control,
  Team Convex Hulls, and total distance / speed calculations.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import logging
from typing import Callable, Mapping

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from futsal.player_id_ocr import (
    TemporalJerseyVoter,
    VLMJerseyOCR,
    compute_crop_quality,
    crop_shorts_region,
    crop_upper_torso,
    normalize_team_key,
    preprocess_for_ocr,
)

LOG = logging.getLogger(__name__)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


class SigLIPEmbedder:
    """Extracts L2-normalized visual appearance embeddings for player Re-ID.

    Uses `google/siglip-base-patch16-224` via Hugging Face `transformers` when loaded,
    or a fast spatial-HSV + color-moment descriptor fallback for lightweight CPU/offline testing.
    """

    def __init__(
        self,
        model_id: str = "google/siglip-base-patch16-224",
        device: str | None = None,
        use_pretrained: bool = False,
        embed_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.use_pretrained = use_pretrained
        self._embed_fn = embed_fn
        self._processor = None
        self._model = None

    def _lazy_load(self) -> None:
        if not self.use_pretrained or self._embed_fn is not None or self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoProcessor

        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id).to(resolved_device)
        self._model.eval()
        self.device = resolved_device

    def embed(self, crop_bgr: np.ndarray | None) -> np.ndarray | None:
        """Return a 1D L2-normalized float32 embedding vector for a player bounding-box crop."""
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        if self._embed_fn is not None:
            vec = np.asarray(self._embed_fn(crop_bgr), dtype=np.float32).ravel()
            return _l2_normalize(vec)

        if self.use_pretrained:
            try:
                self._lazy_load()
                import torch
                from PIL import Image

                rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                inputs = self._processor(images=pil_img, return_tensors="pt").to(self.device)
                with torch.inference_mode():
                    feats = self._model.get_image_features(**inputs)
                vec = feats[0].detach().cpu().numpy().astype(np.float32).ravel()
                return _l2_normalize(vec)
            except Exception:
                # Gracefully fall back to fast spatial HSV descriptor if SigLIP cannot load
                self.use_pretrained = False

        # Lightweight 3-strip spatial HSV + LAB appearance descriptor (upper torso, shorts, socks)
        resized = cv2.resize(crop_bgr, (64, 128), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        strips = [
            hsv[12:56, 8:56],   # Jersey torso
            hsv[56:96, 8:56],   # Shorts
            hsv[96:124, 8:56],  # Socks / shoes
        ]
        parts: list[np.ndarray] = []
        for strip in strips:
            hist_h = cv2.calcHist([strip], [0], None, [16], [0, 180]).ravel()
            hist_s = cv2.calcHist([strip], [1], None, [8], [0, 256]).ravel()
            hist_v = cv2.calcHist([strip], [2], None, [8], [0, 256]).ravel()
            parts.extend([_l2_normalize(hist_h), _l2_normalize(hist_s), _l2_normalize(hist_v)])
        vec = np.concatenate(parts).astype(np.float32)
        return _l2_normalize(vec)


@dataclass
class PlayerProfile:
    """Persistent player identity across rolling substitutions and broken ByteTrack trajectories."""

    team: str
    jersey_number: int
    player_name: str
    active_tracker_id: int | None = None
    historical_tracker_ids: list[int] = field(default_factory=list)
    embeddings: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=16))
    last_seen_frame: int = -1
    is_active: bool = True

    @property
    def profile_id(self) -> str:
        return f"{self.team}:#{self.jersey_number}"

    def add_embedding(self, embedding: np.ndarray | None) -> None:
        if embedding is not None:
            self.embeddings.append(_l2_normalize(np.asarray(embedding, dtype=np.float32).ravel()))

    @property
    def prototype_embedding(self) -> np.ndarray | None:
        if not self.embeddings:
            return None
        mean_vec = np.mean(np.stack(list(self.embeddings), axis=0), axis=0)
        return _l2_normalize(mean_vec)


class PlayerIdentityManager:
    """Stitches broken ByteTrack IDs to persistent `(team, jersey_number)` profiles across substitutions.

    Workflow per frame:
    1. If a `tracker_id` is already bound to a locked `(team, jersey_number)` profile, reuse it and update
       its SigLIP visual memory bank on high-quality crops.
    2. For new or unresolved `tracker_id`s (e.g., player subbing in or re-entering camera view):
       a. Query VLM OCR (`SmolVLM` / `Qwen2-VL`) on 3x CLAHE-enhanced upper-torso and shorts crops.
       b. Once `TemporalJerseyVoter` reaches mode consensus, bind the `tracker_id` to that `(team, jersey_number)`
          `PlayerProfile` and stitch `historical_tracker_ids`.
       c. Prior to OCR convergence (or when the jersey number is occluded), match the track's SigLIP embedding
          against inactive/subbed-out `PlayerProfile`s on the same team via cosine similarity.
    """

    def __init__(
        self,
        ocr: VLMJerseyOCR | None = None,
        embedder: SigLIPEmbedder | None = None,
        voter: TemporalJerseyVoter | None = None,
        roster_map: Mapping[str, Mapping[int, str]] | None = None,
        reid_similarity_threshold: float = 0.78,
        min_crop_quality: float = 50.0,
        entry_ocr_frames: int = 1,
        max_ocr_attempts: int = 14,
        ocr_stride: int = 15,
        query_shorts: bool = False,
        max_jersey_number: int = 99,
    ) -> None:
        self.ocr = ocr
        self.embedder = embedder or SigLIPEmbedder()
        self.roster_map: dict[str, dict[int, str]] = {
            normalize_team_key(team): {int(k): str(v) for k, v in players.items()}
            for team, players in (roster_map or {}).items()
        }
        self.voter = voter or TemporalJerseyVoter(
            roster_map=self.roster_map,
            min_votes=2,
            min_agreement=0.50,
            ocr_stride=ocr_stride,
            max_jersey_number=max_jersey_number,
        )
        self.reid_similarity_threshold = float(reid_similarity_threshold)
        self.min_crop_quality = float(min_crop_quality)
        self.entry_ocr_frames = int(entry_ocr_frames)
        self.max_ocr_attempts = int(max_ocr_attempts)
        self.query_shorts = bool(query_shorts)

        # Persistent profiles keyed by (normalized_team, jersey_number)
        self.profiles: dict[tuple[str, int], PlayerProfile] = {}
        # Mapping from temporary ByteTrack tracker_id -> (normalized_team, jersey_number)
        self.tracker_to_profile: dict[int, tuple[str, int]] = {}
        # Frame index when each tracker_id was first observed
        self.tracker_first_frame: dict[int, int] = {}
        # Count of VLM OCR queries executed per tracker_id
        self.tracker_ocr_attempts: dict[int, int] = {}

    def register_known_vote(
        self,
        tracker_id: int,
        team: str,
        jersey_number: int | None,
        frame_index: int = 0,
        crop_bgr: np.ndarray | None = None,
    ) -> PlayerProfile | None:
        """Feed an external or VLM jersey number observation and stitch into a persistent `PlayerProfile`."""
        tid = int(tracker_id)
        team_key = normalize_team_key(team)
        self.tracker_first_frame.setdefault(tid, frame_index)
        mode_num = self.voter.update(tid, jersey_number, frame_index=frame_index)
        if mode_num is not None:
            return self._bind_tracker_to_profile(tid, team_key, mode_num, frame_index, crop_bgr)
        return None

    def _bind_tracker_to_profile(
        self,
        tracker_id: int,
        team_key: str,
        jersey_number: int,
        frame_index: int,
        crop_bgr: np.ndarray | None = None,
    ) -> PlayerProfile:
        key = (team_key, int(jersey_number))
        player_name = self.roster_map.get(team_key, {}).get(int(jersey_number), f"#{int(jersey_number)}")
        profile = self.profiles.get(key)
        if profile is None:
            profile = PlayerProfile(
                team=team_key,
                jersey_number=int(jersey_number),
                player_name=player_name,
            )
            self.profiles[key] = profile

        profile.active_tracker_id = int(tracker_id)
        if int(tracker_id) not in profile.historical_tracker_ids:
            profile.historical_tracker_ids.append(int(tracker_id))
        profile.last_seen_frame = int(frame_index)
        if crop_bgr is not None:
            profile.add_embedding(self.embedder.embed(crop_bgr))
        self.tracker_to_profile[int(tracker_id)] = key
        return profile

    def _match_visual_memory_bank(
        self,
        crop_bgr: np.ndarray,
        team_key: str,
        occupied_keys: set[tuple[str, int]],
    ) -> PlayerProfile | None:
        """Match a new track's SigLIP embedding against inactive same-team profiles in the memory bank."""
        query_emb = self.embedder.embed(crop_bgr)
        if query_emb is None:
            return None
        best_profile: PlayerProfile | None = None
        best_sim = -1.0
        for key, profile in self.profiles.items():
            if profile.team != team_key or key in occupied_keys:
                continue
            proto = profile.prototype_embedding
            if proto is None:
                continue
            sim = float(np.dot(query_emb, proto))
            if sim >= self.reid_similarity_threshold and sim > best_sim:
                best_sim = sim
                best_profile = profile
        return best_profile

    def update_frame(
        self,
        frame: np.ndarray,
        rows: list[dict],
        frame_index: int,
    ) -> list[dict]:
        """Resolve persistent `(team, jersey_number)` identities for all tracks in `frame_index`."""
        occupied_keys: set[tuple[str, int]] = set()
        h, w = frame.shape[:2]

        # Pass 1: Tracks already bound to a confirmed profile claim their identity (mutual exclusion)
        frame_claimed: dict[tuple[str, int], int] = {}
        for row in rows:
            tid = int(row["track_id"])
            if tid in self.tracker_to_profile:
                key = self.tracker_to_profile[tid]
                if key not in frame_claimed:
                    frame_claimed[key] = tid
                    occupied_keys.add(key)

        # Pass 2: Resolve new / unbound tracks via VLM OCR + SigLIP visual memory bank
        enriched: list[dict] = []
        for row in rows:
            item = dict(row)
            tid = int(item["track_id"])
            role = str(item.get("role", "player"))
            team_key = normalize_team_key(item.get("team"))
            self.tracker_first_frame.setdefault(tid, frame_index)

            x1, y1 = max(0, int(round(float(item["x1"])))), max(0, int(round(float(item["y1"]))))
            x2, y2 = min(w, int(round(float(item["x2"])))), min(h, int(round(float(item["y2"]))))
            full_crop = frame[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else None

            profile: PlayerProfile | None = None
            if tid in self.tracker_to_profile and frame_claimed.get(self.tracker_to_profile[tid]) == tid:
                profile = self.profiles[self.tracker_to_profile[tid]]
                profile.last_seen_frame = frame_index
                if full_crop is not None and (frame_index % 10 == 0):
                    profile.add_embedding(self.embedder.embed(full_crop))
            elif role in ("player", "goalkeeper") and team_key in ("Team A", "Team B"):
                # Aggressive VLM OCR during entry window or scheduled stride (up to max_ocr_attempts)
                age = frame_index - self.tracker_first_frame[tid]
                attempts = self.tracker_ocr_attempts.get(tid, 0)
                should_ocr = (
                    self.ocr is not None
                    and attempts < self.max_ocr_attempts
                    and (age <= self.entry_ocr_frames or self.voter.should_query_vlm(tid, frame_index))
                )
                if should_ocr and self.ocr is not None:
                    self.tracker_ocr_attempts[tid] = attempts + 1
                    box = (float(item["x1"]), float(item["y1"]), float(item["x2"]), float(item["y2"]))
                    torso = crop_upper_torso(frame, box)
                    shorts = crop_shorts_region(frame, box)
                    # Pick higher sharpness/contrast kit region or query torso then shorts
                    pred = None
                    if torso is not None and compute_crop_quality(torso) >= self.min_crop_quality:
                        pred = self.ocr.read_number(preprocess_for_ocr(torso))
                    if self.query_shorts and pred is None and shorts is not None and compute_crop_quality(shorts) >= self.min_crop_quality:
                        pred = self.ocr.read_number(preprocess_for_ocr(shorts))
                    mode_num = self.voter.update(tid, pred, frame_index=frame_index)
                    if mode_num is not None and (team_key, mode_num) not in occupied_keys:
                        profile = self._bind_tracker_to_profile(tid, team_key, mode_num, frame_index, full_crop)
                        occupied_keys.add((team_key, mode_num))

                # Fallback to Visual Memory Bank ONLY when pretrained SigLIP or custom embedder is active
                # (plain HSV histograms are nearly identical across same-team kits and can steal teammate IDs)
                use_visual_reid = self.embedder.use_pretrained or self.embedder._embed_fn is not None
                if profile is None and use_visual_reid and full_crop is not None:
                    matched = self._match_visual_memory_bank(full_crop, team_key, occupied_keys)
                    if matched is not None:
                        profile = self._bind_tracker_to_profile(
                            tid, team_key, matched.jersey_number, frame_index, full_crop
                        )
                        occupied_keys.add((team_key, matched.jersey_number))

            if profile is not None:
                profile.is_active = bool(item.get("is_active", True))
                # Preserve unique raw ByteTrack track_id so possession_owner_id, Detections,
                # and same-number opponents on Team A vs Team B never collide!
                item["raw_tracker_id"] = tid
                item["track_id"] = tid
                item["stitched_tracker_id"] = profile.jersey_number
                item["jersey_number"] = profile.jersey_number
                item["player_name"] = profile.player_name
                item["profile_id"] = profile.profile_id
            else:
                item["raw_tracker_id"] = tid
                item["stitched_tracker_id"] = tid
                item.setdefault("jersey_number", None)
                item.setdefault("player_name", None)
                item.setdefault("profile_id", f"{team_key}:track_{tid}")

            enriched.append(item)
        return enriched

    def backfill_identities(self, rows: list[dict]) -> list[dict]:
        """Retroactively apply confirmed `(team, jersey_number)` profiles to earlier frames of the same track.

        Prevents player labels from switching mid-clip once OCR locks onto a clear torso view,
        while preserving same-frame team mutual exclusion.
        """
        if not rows or not self.tracker_to_profile:
            return rows
        used_per_frame: dict[int, set[tuple[str, int]]] = {}
        for row in rows:
            f_idx = int(row.get("frame_index", 0))
            raw_j = row.get("jersey_number")
            if raw_j not in ("", None) and not (isinstance(raw_j, float) and np.isnan(raw_j)):
                used_per_frame.setdefault(f_idx, set()).add(
                    (normalize_team_key(row.get("team")), int(float(raw_j)))
                )

        out: list[dict] = []
        for row in rows:
            item = dict(row)
            raw_j = item.get("jersey_number")
            has_jersey = raw_j not in ("", None) and not (isinstance(raw_j, float) and np.isnan(raw_j))
            if not has_jersey:
                tid = int(item.get("raw_tracker_id") if item.get("raw_tracker_id") not in ("", None) else item["track_id"])
                key = self.tracker_to_profile.get(tid)
                if key is not None:
                    f_idx = int(item.get("frame_index", 0))
                    used = used_per_frame.setdefault(f_idx, set())
                    if key not in used:
                        profile = self.profiles[key]
                        item["stitched_tracker_id"] = profile.jersey_number
                        item["jersey_number"] = profile.jersey_number
                        item["player_name"] = profile.player_name
                        item["profile_id"] = profile.profile_id
                        used.add(key)
            out.append(item)
        return out


@dataclass(frozen=True)
class SubstitutionZone:
    """Metric 2D court interval defining a touchline substitution zone."""

    x_min_m: float
    x_max_m: float
    y_edge_m: float  # 0.0 (top touchline) or 20.0 (bottom touchline)
    corridor_depth_m: float = 0.65


class InPlayBoundaryFilter:
    """Epic 3: Filters bench and substitution-zone players out of in-play tactical & physical analytics.

    Uses the 3x3 homography matrix `H_img_to_pitch` (or pre-projected `(pitch_x_m, pitch_y_m)`)
    to test whether each player's bottom-center coordinate `(0.5 * (x1 + x2), y2)` lies inside
    the active 40x20m court boundary and outside the touchline substitution zones.
    """

    def __init__(
        self,
        pitch_length_m: float = 40.0,
        pitch_width_m: float = 20.0,
        boundary_margin_m: float = 0.35,
        substitution_zones: tuple[SubstitutionZone, ...] | None = None,
        exit_confirm_frames: int = 2,
        enter_confirm_frames: int = 2,
    ) -> None:
        self.pitch_length_m = float(pitch_length_m)
        self.pitch_width_m = float(pitch_width_m)
        self.boundary_margin_m = float(boundary_margin_m)
        # FIFA Futsal Law 3: Substitution zones are 5m long (10m..15m and 25m..30m from left goal line)
        self.substitution_zones = substitution_zones or (
            SubstitutionZone(x_min_m=10.0, x_max_m=15.0, y_edge_m=0.0, corridor_depth_m=0.45),
            SubstitutionZone(x_min_m=25.0, x_max_m=30.0, y_edge_m=0.0, corridor_depth_m=0.45),
        )
        self.exit_confirm_frames = max(1, int(exit_confirm_frames))
        self.enter_confirm_frames = max(1, int(enter_confirm_frames))
        self._active_state: dict[tuple[int, int], bool] = {}
        self._streak_count: dict[tuple[int, int], int] = {}

    @staticmethod
    def project_bottom_center(
        box_xyxy: np.ndarray | list[float] | tuple[float, float, float, float],
        homography_img_to_pitch: np.ndarray,
    ) -> tuple[float, float] | None:
        """Project bottom-center pixel `(0.5*(x1+x2), y2)` through 3x3 `homography_img_to_pitch`."""
        H = np.asarray(homography_img_to_pitch, dtype=np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all():
            return None
        x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
        foot_px = np.array([[[0.5 * (x1 + x2), y2]]], dtype=np.float64)
        projected = cv2.perspectiveTransform(foot_px, H)[0, 0]
        if not np.isfinite(projected).all():
            return None
        return float(projected[0]), float(projected[1])

    def classify_point(self, pitch_x_m: float | None, pitch_y_m: float | None) -> tuple[bool, str]:
        """Return `(raw_is_active, boundary_status)` for a 2D metric coordinate `(pitch_x_m, pitch_y_m)`."""
        if pitch_x_m is None or pitch_y_m is None or not (np.isfinite(pitch_x_m) and np.isfinite(pitch_y_m)):
            return False, "uncalibrated"

        x, y = float(pitch_x_m), float(pitch_y_m)
        eps = self.boundary_margin_m

        # 1. Outside the outer playing court + touchline margin -> bench / run-off area
        if x < -eps or x > self.pitch_length_m + eps or y < -eps or y > self.pitch_width_m + eps:
            return False, "out_of_bounds_bench"

        # 2. Check FIFA touchline substitution zones
        for zone in self.substitution_zones:
            if zone.x_min_m <= x <= zone.x_max_m:
                if abs(y - zone.y_edge_m) <= zone.corridor_depth_m and (y < 0.0 or y > self.pitch_width_m):
                    return False, "substitution_zone"
                if y < 0.15 and zone.y_edge_m == 0.0:
                    return False, "substitution_zone"
                if y > self.pitch_width_m - 0.15 and zone.y_edge_m == self.pitch_width_m:
                    return False, "substitution_zone"

        return True, "in_play"

    def update_row(
        self,
        row: dict,
        homography_img_to_pitch: np.ndarray | None = None,
    ) -> dict:
        """Evaluate a player track row and set `is_active` and `boundary_status` with hysteresis."""
        item = dict(row)
        state_key = (int(item.get("segment_id", 0)), int(item["track_id"]))

        px = item.get("pitch_x_m")
        py = item.get("pitch_y_m")
        if (px in ("", None) or py in ("", None)) and homography_img_to_pitch is not None:
            proj = self.project_bottom_center(
                (item["x1"], item["y1"], item["x2"], item["y2"]),
                homography_img_to_pitch,
            )
            if proj is not None:
                px, py = proj
                item["pitch_x_m"], item["pitch_y_m"] = px, py
                item["position_valid"] = True

        px_val = float(px) if px not in ("", None) and not (isinstance(px, float) and np.isnan(px)) else None
        py_val = float(py) if py not in ("", None) and not (isinstance(py, float) and np.isnan(py)) else None

        raw_active, status = self.classify_point(px_val, py_val)
        current = self._active_state.get(state_key, raw_active)

        if raw_active == current:
            self._streak_count[state_key] = 0
        else:
            self._streak_count[state_key] = self._streak_count.get(state_key, 0) + 1
            needed = self.enter_confirm_frames if raw_active else self.exit_confirm_frames
            if self._streak_count[state_key] >= needed:
                current = raw_active
                self._active_state[state_key] = current
                self._streak_count[state_key] = 0

        self._active_state.setdefault(state_key, current)
        item["is_active"] = bool(current)
        item["boundary_status"] = status if not current else "in_play"
        return item

    def filter_frame_rows(
        self,
        rows: list[dict],
        homography_img_to_pitch: np.ndarray | None = None,
    ) -> list[dict]:
        """Annotate all rows in a frame with `is_active` and `boundary_status`."""
        return [self.update_row(r, homography_img_to_pitch=homography_img_to_pitch) for r in rows]


def _compute_max_peer_iou(index: int, boxes: np.ndarray) -> float:
    """Return the maximum IoU of `boxes[index]` against all other boxes in the same frame."""
    if len(boxes) <= 1:
        return 0.0
    a = boxes[index]
    x1 = np.maximum(a[0], boxes[:, 0])
    y1 = np.maximum(a[1], boxes[:, 1])
    x2 = np.minimum(a[2], boxes[:, 2])
    y2 = np.minimum(a[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(1e-6, float((a[2] - a[0]) * (a[3] - a[1])))
    area_b = np.maximum(1e-6, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    iou = inter / np.maximum(area_a + area_b - inter, 1e-6)
    iou[index] = 0.0
    return float(np.max(iou))


class TrackJerseyResolver:
    """Two-stage track-level jersey resolver: Top-K sharpest unoccluded crops + global Hungarian assignment.

    Eliminates early-frame blurry misreads by scanning each track's full lifespan, harvesting only the
    `top_k` sharpest, largest, non-overlapping torso crops (spaced at least `min_frame_gap` frames apart),
    running OCR once on those clean crops, and solving optimal 1-to-1 jersey assignment per `(segment, team)`.
    """

    def __init__(
        self,
        ocr: object | None = None,
        embedder: SigLIPEmbedder | None = None,
        roster_map: Mapping[str, Mapping[int, str]] | None = None,
        top_k: int = 8,
        min_frame_gap: int = 6,
        max_peer_iou: float = 0.15,
        min_box_width: float = 20.0,
        min_box_height: float = 42.0,
        min_votes: int = 2,
        min_agreement: float = 0.40,
        max_jersey_number: int = 99,
        reid_similarity_threshold: float = 0.80,
    ) -> None:
        self.ocr = ocr
        self.embedder = embedder or SigLIPEmbedder()
        self.roster_map: dict[str, dict[int, str]] = {
            normalize_team_key(team): {int(k): str(v) for k, v in players.items()}
            for team, players in (roster_map or {}).items()
        }
        self.top_k = max(1, int(top_k))
        self.min_frame_gap = max(1, int(min_frame_gap))
        self.max_peer_iou = float(max_peer_iou)
        self.min_box_width = float(min_box_width)
        self.min_box_height = float(min_box_height)
        self.min_votes = max(1, int(min_votes))
        self.min_agreement = float(min_agreement)
        self.max_jersey_number = int(max_jersey_number)
        self.reid_similarity_threshold = float(reid_similarity_threshold)

        # (segment_id, track_id) -> list of (quality_score, frame_index, torso_crop_bgr)
        self._candidates: dict[tuple[int, int], list[tuple[float, int, np.ndarray]]] = {}
        # (segment_id, track_id) -> list of (quality_score, full_crop_bgr) for optional SigLIP Re-ID
        self._full_crops: dict[tuple[int, int], list[tuple[float, np.ndarray]]] = {}
        self._track_team: dict[tuple[int, int], Counter] = {}
        # (segment_id, track_id) -> set of frame indices where track appeared (for temporal overlap conflict graph)
        self._track_frames: dict[tuple[int, int], set[int]] = {}
        self.profiles: dict[tuple[str, int], PlayerProfile] = {}
        self.track_assignments: dict[tuple[int, int], tuple[str, int, str]] = {}
        self.raw_votes_log: dict[tuple[int, int], list[int | None]] = {}

    def collect_frame(self, frame: np.ndarray, rows: list[dict], frame_index: int) -> None:
        """Score and keep the top-K cleanest unoccluded torso crops per track from `frame`."""
        if not rows or frame is None or frame.size == 0:
            return
        h, w = frame.shape[:2]
        boxes = np.asarray(
            [[float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])] for r in rows],
            dtype=np.float64,
        )
        for i, row in enumerate(rows):
            role = str(row.get("role", "player"))
            if role not in ("player", "goalkeeper"):
                continue
            team_key = normalize_team_key(row.get("team"))
            if team_key not in ("Team A", "Team B"):
                continue
            seg = int(row.get("segment_id", 0))
            tid = int(row.get("raw_tracker_id") if row.get("raw_tracker_id") not in ("", None) else row["track_id"])
            tkey = (seg, tid)
            self._track_team.setdefault(tkey, Counter())[team_key] += 1
            self._track_frames.setdefault(tkey, set()).add(int(frame_index))

            x1, y1, x2, y2 = boxes[i]
            bw, bh = x2 - x1, y2 - y1
            if bw < self.min_box_width or bh < self.min_box_height:
                continue
            aspect = bw / max(1.0, bh)
            if not (0.18 <= aspect <= 0.95):
                continue
            peer_iou = _compute_max_peer_iou(i, boxes)
            if peer_iou > self.max_peer_iou:
                continue

            torso = crop_upper_torso(frame, boxes[i])
            if torso is None:
                continue
            q = compute_crop_quality(torso) * (1.0 - peer_iou) * min(2.0, bh / 80.0)
            if q <= 0.0:
                continue

            bucket = self._candidates.setdefault(tkey, [])
            # Enforce temporal spacing so top_k captures distinct poses rather than consecutive duplicates
            replaced = False
            for idx_b, (old_q, old_f, _) in enumerate(bucket):
                if abs(frame_index - old_f) < self.min_frame_gap:
                    if q > old_q:
                        bucket[idx_b] = (q, int(frame_index), torso)
                    replaced = True
                    break
            if not replaced:
                if len(bucket) < self.top_k:
                    bucket.append((q, int(frame_index), torso))
                else:
                    min_idx = min(range(len(bucket)), key=lambda k: bucket[k][0])
                    if q > bucket[min_idx][0]:
                        bucket[min_idx] = (q, int(frame_index), torso)

            # Save up to 4 sharpest full-body crops for optional SigLIP cross-cut Re-ID
            fx1, fy1 = max(0, int(round(x1))), max(0, int(round(y1)))
            fx2, fy2 = min(w, int(round(x2))), min(h, int(round(y2)))
            if fx2 > fx1 and fy2 > fy1:
                fb = self._full_crops.setdefault(tkey, [])
                if len(fb) < 4:
                    fb.append((q, frame[fy1:fy2, fx1:fx2].copy()))
                else:
                    min_fi = min(range(len(fb)), key=lambda k: fb[k][0])
                    if q > fb[min_fi][0]:
                        fb[min_fi] = (q, frame[fy1:fy2, fx1:fx2].copy())

    def resolve(self) -> dict[tuple[int, int], tuple[str, int, str]]:
        """Run OCR on top-K crops per track, then solve optimal 1-to-1 Hungarian assignment per (segment, team)."""
        self.profiles.clear()
        self.track_assignments.clear()
        self.raw_votes_log.clear()

        if self.ocr is None:
            return {}

        # Step 1: Query OCR on ONLY the top-K cleanest crops per track and build quality-weighted vote scores
        # Group eligible track vote dicts by (segment_id, team_key)
        grouped_scores: dict[tuple[int, str], dict[tuple[int, int], dict[int, float]]] = {}
        total_crops = sum(len(v) for v in self._candidates.values())
        LOG.info(
            "TrackJerseyResolver: running OCR on %d top-K sharp crops across %d tracks",
            total_crops,
            len(self._candidates),
        )

        for tkey, samples in sorted(self._candidates.items()):
            seg, _tid = tkey
            team_key = self._track_team[tkey].most_common(1)[0][0]
            # Sort sharpest first
            samples_sorted = sorted(samples, key=lambda s: -s[0])
            vote_weights: dict[int, float] = {}
            vote_counts: Counter[int] = Counter()
            raw_reads: list[int | None] = []

            high_conf_unanimous = 0
            for quality, _f_idx, crop in samples_sorted:
                proc_crop = preprocess_for_ocr(crop)
                if hasattr(self.ocr, "read_number_with_confidence"):
                    pred, conf = self.ocr.read_number_with_confidence(proc_crop)
                else:
                    pred, conf = self.ocr.read_number(proc_crop), 1.0
                raw_reads.append(pred)
                if pred is not None and 1 <= int(pred) <= self.max_jersey_number:
                    num = int(pred)
                    vote_counts[num] += 1
                    vote_weights[num] = vote_weights.get(num, 0.0) + float(np.log1p(quality)) * max(0.1, float(conf))
                    if float(conf) >= 0.85 and len(vote_counts) == 1:
                        high_conf_unanimous += 1
                        if high_conf_unanimous >= 4:
                            break

            self.raw_votes_log[tkey] = raw_reads
            valid_total = sum(vote_counts.values())
            if valid_total < self.min_votes:
                continue

            eligible_jerseys: dict[int, float] = {}
            for num, cnt in vote_counts.items():
                agreement = cnt / valid_total
                if cnt >= self.min_votes and agreement >= self.min_agreement:
                    # Prefer higher count, higher agreement, and sharper crops
                    eligible_jerseys[num] = vote_weights[num] * agreement * float(cnt)
            if eligible_jerseys:
                grouped_scores.setdefault((seg, team_key), {})[tkey] = eligible_jerseys

        # Step 2: Iterative conflict-aware Hungarian assignment per (segment_id, team_key).
        # Overlapping tracks (sharing >= 2 frames) can NEVER receive the same jersey number,
        # while disjoint track fragments of the same player in a long broadcast segment can stitch cleanly.
        for (seg, team_key), track_dict in sorted(grouped_scores.items()):
            remaining = sorted(track_dict.keys())
            assigned_in_group: list[tuple[tuple[int, int], int]] = []

            while remaining:
                # Filter each remaining track's eligible jerseys against temporally overlapping assigned tracks
                active_tracks: list[tuple[int, int]] = []
                filtered_scores: dict[tuple[int, int], dict[int, float]] = {}
                for tk in remaining:
                    tk_frames = self._track_frames.get(tk, set())
                    blocked: set[int] = set()
                    for atk, ajnum in assigned_in_group:
                        a_frames = self._track_frames.get(atk, set())
                        # Overlap check: empty frame sets default to conflicting (safe fallback)
                        if not tk_frames or not a_frames or len(tk_frames & a_frames) >= 2:
                            blocked.add(ajnum)
                    avail = {j: sc for j, sc in track_dict[tk].items() if j not in blocked}
                    if avail:
                        active_tracks.append(tk)
                        filtered_scores[tk] = avail

                if not active_tracks:
                    break
                jersey_set = sorted({j for jmap in filtered_scores.values() for j in jmap})
                mat = np.zeros((len(active_tracks), len(jersey_set)), dtype=np.float64)
                for ti, tk in enumerate(active_tracks):
                    for ji, jnum in enumerate(jersey_set):
                        mat[ti, ji] = filtered_scores[tk].get(jnum, 0.0)

                row_ind, col_ind = linear_sum_assignment(-mat)
                newly_assigned: set[tuple[int, int]] = set()
                for ti, ji in zip(row_ind, col_ind):
                    if mat[ti, ji] <= 0.0:
                        continue
                    tk = active_tracks[ti]
                    jnum = jersey_set[ji]
                    pname = self.roster_map.get(team_key, {}).get(jnum, f"#{jnum}")
                    self.track_assignments[tk] = (team_key, jnum, pname)
                    assigned_in_group.append((tk, jnum))
                    newly_assigned.add(tk)
                    profile = self.profiles.setdefault(
                        (team_key, jnum),
                        PlayerProfile(team=team_key, jersey_number=jnum, player_name=pname),
                    )
                    profile.active_tracker_id = tk[1]
                    if tk[1] not in profile.historical_tracker_ids:
                        profile.historical_tracker_ids.append(tk[1])
                    if self.embedder.use_pretrained or self.embedder._embed_fn is not None:
                        for _, fcrop in self._full_crops.get(tk, []):
                            profile.add_embedding(self.embedder.embed(fcrop))

                if not newly_assigned:
                    break
                remaining = [tk for tk in remaining if tk not in newly_assigned]

        # Step 3: Optional pretrained SigLIP visual stitching for unresolved tracks across segments/fragments
        if self.embedder.use_pretrained or self.embedder._embed_fn is not None:
            for tk in sorted(self._full_crops.keys()):
                if tk in self.track_assignments or tk not in self._track_team:
                    continue
                seg, tid = tk
                team_key = self._track_team[tk].most_common(1)[0][0]
                tk_frames = self._track_frames.get(tk, set())
                blocked_jerseys: set[int] = set()
                for atk, (atm, ajnum, _) in self.track_assignments.items():
                    if atm != team_key or atk[0] != seg:
                        continue
                    a_frames = self._track_frames.get(atk, set())
                    if not tk_frames or not a_frames or len(tk_frames & a_frames) >= 2:
                        blocked_jerseys.add(ajnum)
                embs = [self.embedder.embed(fc) for _, fc in self._full_crops[tk]]
                embs = [e for e in embs if e is not None]
                if not embs:
                    continue
                query = _l2_normalize(np.mean(np.stack(embs, axis=0), axis=0))
                best_prof, best_sim = None, -1.0
                for (ptm, pj), prof in self.profiles.items():
                    if ptm != team_key or pj in blocked_jerseys or prof.prototype_embedding is None:
                        continue
                    sim = float(np.dot(query, prof.prototype_embedding))
                    if sim >= self.reid_similarity_threshold and sim > best_sim:
                        best_sim, best_prof = sim, prof
                if best_prof is not None:
                    self.track_assignments[tk] = (team_key, best_prof.jersey_number, best_prof.player_name)
                    if tid not in best_prof.historical_tracker_ids:
                        best_prof.historical_tracker_ids.append(tid)

        LOG.info(
            "TrackJerseyResolver: assigned %d tracks across %d persistent jersey profiles",
            len(self.track_assignments),
            len(self.profiles),
        )
        return self.track_assignments

    def apply_to_rows(self, rows: list[dict]) -> list[dict]:
        """Apply globally resolved `(team, jersey_number, player_name)` to all frames of each track."""
        out: list[dict] = []
        for row in rows:
            item = dict(row)
            seg = int(item.get("segment_id", 0))
            tid = int(item.get("raw_tracker_id") if item.get("raw_tracker_id") not in ("", None) else item["track_id"])
            team_key = normalize_team_key(item.get("team"))
            item["raw_tracker_id"] = tid
            item["track_id"] = tid
            assigned = self.track_assignments.get((seg, tid))
            if assigned is not None:
                a_team, jnum, pname = assigned
                item["stitched_tracker_id"] = jnum
                item["jersey_number"] = jnum
                item["player_name"] = pname
                item["profile_id"] = f"{a_team}:#{jnum}"
            else:
                item["stitched_tracker_id"] = tid
                item["jersey_number"] = None
                item["player_name"] = None
                item["profile_id"] = f"{team_key}:track_{tid}"
            out.append(item)
        return out
