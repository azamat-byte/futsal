"""Small Roboflow HTTP boundary; all downstream code uses Supervision detections."""

from __future__ import annotations

import base64
import logging
import re
import time
from typing import Protocol

import cv2
import numpy as np
import requests
import supervision as sv

from .config import DetectorConfig

LOG = logging.getLogger(__name__)


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> sv.Detections:
        """Return source-pixel boxes, confidences, class_name and role data."""
        ...

    def infer(self, frame: np.ndarray) -> dict:
        """Raw response for other tasks, including the separate pitch keypoint model."""
        ...


def parse_predictions(payload: dict, shape: tuple[int, ...], config: DetectorConfig) -> sv.Detections:
    """Validate the model response, clip boxes, and resolve roles by class NAME."""
    if not isinstance(payload, dict) or not isinstance(payload.get("predictions"), list):
        raise ValueError("Expected a Roboflow object-detection response with a predictions list")
    rows = []
    height, width = shape[:2]
    class_map = {name.strip().lower(): role for name, role in config.class_map.items()}
    for prediction in payload["predictions"]:
        try:
            name = str(prediction["class"]).strip().lower()
            role = class_map.get(name)
            if role is None:
                raise ValueError(f"Unmapped detection class {name!r}; update detector.class_map")
            x, y, w, h, score = (float(prediction[k]) for k in ("x", "y", "width", "height", "confidence"))
            if not np.isfinite([x, y, w, h, score]).all() or not 0 <= score <= 1 or w <= 0 or h <= 0:
                continue
            if score < config.confidence:
                continue
            box = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2], dtype=np.float32)
            box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
            if np.any(box[2:] - box[:2] < 1):
                continue
            # Class IDs are retained as metadata, never used to guess team/role.
            rows.append((box, score, int(prediction["class_id"]), name, role))
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed Roboflow detection prediction") from error
    if not rows:
        return sv.Detections.empty()
    return sv.Detections(
        xyxy=np.array([r[0] for r in rows], dtype=np.float32),
        confidence=np.array([r[1] for r in rows], dtype=np.float32),
        class_id=np.array([r[2] for r in rows], dtype=int),
        data={"class_name": np.array([r[3] for r in rows]), "role": np.array([r[4] for r in rows])},
    )


def person_detections(detections: sv.Detections, nms_iou: float) -> sv.Detections:
    """Deduplicate across person roles without allowing a ball to suppress a person."""
    if not len(detections):
        return sv.Detections.empty()
    people = detections[np.isin(detections.data["role"], ["player", "goalkeeper", "referee"])]
    return people.with_nms(threshold=nms_iou, class_agnostic=True)


def ball_detections(detections: sv.Detections, nms_iou: float = 0.5) -> sv.Detections:
    """Extract ball detections cleanly without interfering with person NMS."""
    if not len(detections):
        return sv.Detections.empty()
    balls = detections[detections.data["role"] == "ball"]
    return balls.with_nms(threshold=nms_iou, class_agnostic=True) if len(balls) else sv.Detections.empty()


def number_detections(
    detections: sv.Detections,
    nms_iou: float = 0.5,
    min_confidence: float = 0.20,
) -> sv.Detections:
    """Extract jersey-number box detections cleanly without interfering with player/ball NMS."""
    if not len(detections):
        return sv.Detections.empty()
    mask = detections.data["role"] == "number"
    if detections.confidence is not None:
        mask = mask & (detections.confidence >= float(min_confidence))
    nums = detections[mask]
    return nums.with_nms(threshold=nms_iou, class_agnostic=True) if len(nums) else sv.Detections.empty()


def resolve_sdk_model_id(model_id: str) -> str:
    """Normalize Roboflow serverless model IDs (e.g. workspace/project-2-rfdetr-medium-t1 -> project/2)."""
    slug = model_id.split("/", 1)[-1] if model_id.count("/") == 1 else model_id
    # Already project/version (e.g. "new_futsal/2")
    if re.fullmatch(r"[\w.-]+/\d+", model_id):
        return model_id
    # Match Roboflow RF-DETR / serverless slugs like "<project>-<version>-rfdetr-..." or "<project>-<version>-..."
    match = re.match(r"^([\w-]+?)-(\d+)-(?:rfdetr|yolo|keypoint|detr|model|t\d).*$", slug, flags=re.IGNORECASE)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    return slug


class RoboflowDetector:
    """Serverless /model-id API or in-process Roboflow `inference` GPU SDK (when installed).

    Automatically uses `inference.get_model(model_id, api_key=...)` on GPU when the
    `inference` package is installed (e.g. on Google Colab), and falls back to the
    serverless HTTP API otherwise.
    """

    def __init__(self, config: DetectorConfig, api_key: str, prefer_local_sdk: bool = True) -> None:
        if not api_key.strip():
            raise ValueError("Set ROBOFLOW_API_KEY before running hosted inference")
        self.config = config
        self._sdk_model = None
        if prefer_local_sdk and "serverless.roboflow.com" in config.api_url:
            try:
                from inference import get_model  # type: ignore[import-not-found]
            except ImportError:
                get_model = None
            if get_model is not None:
                candidates = [resolve_sdk_model_id(config.model_id)]
                if config.model_id not in candidates:
                    candidates.append(config.model_id)
                last_exc: Exception | None = None
                for cand_id in candidates:
                    try:
                        self._sdk_model = get_model(model_id=cand_id, api_key=api_key.strip())
                        LOG.info("Loaded Roboflow model %s directly via local inference SDK", cand_id)
                        break
                    except Exception as exc:
                        last_exc = exc
                if self._sdk_model is None and last_exc is not None:
                    LOG.warning(
                        "Local Roboflow inference SDK could not load %s (%s); falling back to serverless HTTP API",
                        config.model_id,
                        type(last_exc).__name__,
                    )
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/x-www-form-urlencoded",
        })

    def detect(self, frame: np.ndarray) -> sv.Detections:
        return parse_predictions(self.infer(frame), frame.shape, self.config)

    def infer(self, frame: np.ndarray) -> dict:
        if self._sdk_model is not None:
            res = self._sdk_model.infer(
                frame,
                confidence=self.config.confidence,
                iou_threshold=self.config.nms_iou,
            )
            item = res[0] if isinstance(res, list) else res
            if isinstance(item, dict):
                return item
            if hasattr(item, "model_dump"):
                return item.model_dump(by_alias=True)
            if hasattr(item, "dict"):
                return item.dict(by_alias=True)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError("Could not encode video frame for inference")
        body = base64.b64encode(encoded.tobytes()).decode("ascii")
        endpoint = f"{self.config.api_url.rstrip('/')}/{self.config.model_id}"
        for attempt in range(self.config.attempts):
            try:
                response = self.session.post(
                    endpoint, data=body,
                    params={"confidence": round(100 * self.config.confidence, 4),
                            "overlap": round(100 * self.config.nms_iou, 4), "format": "json"},
                    timeout=(10, self.config.timeout_s), allow_redirects=False,
                )
            except (requests.Timeout, requests.ConnectionError):
                if attempt + 1 == self.config.attempts:
                    raise RuntimeError("Inference connection failed after bounded retries") from None
            else:
                with response:
                    if response.status_code == 200:
                        try:
                            payload = response.json()
                        except ValueError:
                            raise RuntimeError("Inference returned invalid JSON") from None
                        return payload
                    if response.status_code not in {429, 500, 502, 503, 504}:
                        raise RuntimeError(
                            f"Inference HTTP {response.status_code}; check model ID, key and endpoint access"
                        )
                    if attempt + 1 == self.config.attempts:
                        raise RuntimeError(f"Inference HTTP {response.status_code} after bounded retries")
            LOG.warning("Transient inference failure; retry %d/%d", attempt + 2, self.config.attempts)
            time.sleep(min(2 ** attempt, 4))
        raise RuntimeError("Inference exhausted retries")

    def close(self) -> None:
        self.session.close()


class LocalYoloDetector:
    """Local Ultralytics YOLO detector adapter implementing Phase 1's Detector protocol."""

    def __init__(
        self,
        weights_path: str | object = "best.pt",
        config: DetectorConfig | None = None,
        device: str | int = 0,
        imgsz: int = 960,
    ) -> None:
        from pathlib import Path
        from ultralytics import YOLO

        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Local detector weights not found: {path}")
        self.config = config or DetectorConfig()
        self.model = YOLO(str(path))
        self.device = device
        self.imgsz = imgsz
        self._last_frame_id: int | None = None
        self._last_detections: sv.Detections | None = None

    def infer(self, frame: np.ndarray) -> dict:
        res = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=min(0.08, self.config.confidence),
            iou=self.config.nms_iou,
            device=self.device,
            half=False,
            verbose=False,
        )[0]
        predictions = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cid in zip(xyxy, confs, cls_ids):
                raw_name = str(res.names.get(int(cid), "player")).strip().lower()
                if "player" in raw_name:
                    mapped_name = "player"
                elif "goalkeeper" in raw_name or "gk" in raw_name:
                    mapped_name = "goalkeeper"
                elif "ref" in raw_name:
                    mapped_name = "referee"
                elif "ball" in raw_name:
                    mapped_name = "ball"
                elif "number" in raw_name:
                    mapped_name = "number"
                else:
                    mapped_name = raw_name
                x1, y1, x2, y2 = map(float, box)
                predictions.append({
                    "x": 0.5 * (x1 + x2),
                    "y": 0.5 * (y1 + y2),
                    "width": max(1.0, x2 - x1),
                    "height": max(1.0, y2 - y1),
                    "confidence": float(conf),
                    "class": mapped_name,
                    "class_id": int(cid),
                })
        return {"predictions": predictions}

    def detect(self, frame: np.ndarray) -> sv.Detections:
        return parse_predictions(self.infer(frame), frame.shape, self.config)

    def close(self) -> None:
        pass
