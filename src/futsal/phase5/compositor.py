"""Broadcast video compositor and FFmpeg H.264 + AAC audio muxer."""

from __future__ import annotations

import logging
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import supervision as sv

from futsal.phase4.pipeline import PossessionAnnotator

LOG = logging.getLogger(__name__)


def find_ffmpeg() -> str | None:
    """Resolve system ffmpeg or imageio_ffmpeg binary."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError, OSError):
        return None


def mux_h264_with_audio(
    raw_mp4: Path,
    source_video: Path,
    output_mp4: Path,
    start_frame: int,
    frames_processed: int,
    fps: float,
) -> bool:
    """Transcode raw MP4V video to browser-compatible H.264 (yuv420p) and mux source audio slice."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        shutil.copy2(raw_mp4, output_mp4)
        return False

    start_s = start_frame / fps
    duration_s = frames_processed / fps
    staging = output_mp4.with_suffix(".staging.mp4")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(raw_mp4),
        "-ss",
        f"{start_s:.6f}",
        "-t",
        f"{duration_s:.6f}",
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(staging),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
        if res.returncode == 0 and staging.is_file() and staging.stat().st_size > 0:
            staging.replace(output_mp4)
            return True
        LOG.warning("FFmpeg H.264 muxing failed: %s", res.stderr[-500:])
    except OSError as exc:
        LOG.warning("FFmpeg execution error: %s", exc)
    finally:
        if staging.exists():
            staging.unlink(missing_ok=True)

    shutil.copy2(raw_mp4, output_mp4)
    return False


def transcode_h264_silent(raw_mp4: Path, output_mp4: Path) -> bool:
    """Transcode a silent raw MP4V video (e.g. standalone radar) to browser/Colab-playable H.264."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        shutil.copy2(raw_mp4, output_mp4)
        return False
    staging = output_mp4.with_suffix(".staging.mp4")
    cmd = [
        ffmpeg, "-nostdin", "-y", "-loglevel", "error",
        "-i", str(raw_mp4),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-movflags", "+faststart",
        str(staging),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
        if res.returncode == 0 and staging.is_file() and staging.stat().st_size > 0:
            staging.replace(output_mp4)
            return True
        LOG.warning("FFmpeg silent H.264 transcode failed: %s", res.stderr[-500:])
    except OSError as exc:
        LOG.warning("FFmpeg execution error: %s", exc)
    finally:
        if staging.exists():
            staging.unlink(missing_ok=True)
    shutil.copy2(raw_mp4, output_mp4)
    return False


class BroadcastCompositor:
    """Composites player boxes, IDs, speeds, ankle keypoints, ball trails, HUD, and 2D radar."""

    def __init__(
        self,
        radar_opacity: float = 0.85,
        trail_length: int = 20,
        team_names: dict[str, str] | None = None,
    ) -> None:
        if not 0.1 <= radar_opacity <= 1.0:
            raise ValueError("radar_opacity must be in [0.1, 1.0]")
        self.radar_opacity = radar_opacity
        self.team_names = {"team_a": "Team A", "team_b": "Team B", **(team_names or {})}
        self.annotator = PossessionAnnotator(trail_length=trail_length, team_names=self.team_names)

    def reset(self) -> None:
        self.annotator.reset_trail()

    @staticmethod
    def render_paused_frame(frame: np.ndarray, scene_label: str = "Replay / Close-up") -> np.ndarray:
        """Render clean raw non-broadcast footage with a subtle tracking-paused status pill."""
        scene = frame.copy()
        h, w = scene.shape[:2]
        banner = f"TRACKING PAUSED  |  {scene_label} - Waiting for Broadcast Camera"
        (tw, _), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 1)
        x0, x1 = 16, min(w - 16, 16 + tw + 26)
        y0, y1 = h - 52, h - 16
        overlay = scene.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.82, scene, 0.18, 0, scene)
        cv2.rectangle(scene, (x0, y0), (x1, y1), (70, 195, 255), 1, cv2.LINE_AA)
        cv2.circle(scene, (x0 + 14, (y0 + y1) // 2), 5, (70, 195, 255), -1, cv2.LINE_AA)
        cv2.putText(
            scene,
            banner,
            (x0 + 26, y1 - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (225, 240, 255),
            1,
            cv2.LINE_AA,
        )
        return scene

    def render_frame(
        self,
        frame: np.ndarray,
        tracks: sv.Detections,
        rows: list[dict],
        feet: dict[int, list[list[float]]],
        ball: dict | None,
        possession: dict,
        emitted_events: list[dict],
        radar_img: np.ndarray,
        frame_index: int,
        segment_id: int,
        team_a_control_pct: float | None = None,
        team_a_possession_pct: float | None = None,
    ) -> np.ndarray:
        scene = self.annotator.annotate_phase4(
            frame=frame,
            tracks=tracks,
            rows=rows,
            feet=feet,
            ball=ball,
            possession=possession,
            emitted_events=emitted_events,
            frame_index=frame_index,
            segment_id=segment_id,
        )

        # Draw top-center broadcast telemetry bar (avoids TV channel logo in top-right)
        h, w = scene.shape[:2]
        ta = self.team_names.get("team_a", "Team A")
        tb = self.team_names.get("team_b", "Team B")
        hud_w = min(w - 20, 480)
        if hud_w > 200:
            x0 = max(10, (w - hud_w) // 2)
            x1 = min(w - 10, x0 + hud_w)
            cv2.rectangle(scene, (x0, 4), (x1, 56), (20, 25, 30), -1)
            cv2.rectangle(scene, (x0, 4), (x1, 56), (65, 85, 105), 1)
            ctrl_txt = (
                f"Pitch Control  {ta}: {team_a_control_pct:4.1f}% | {tb}: {100.0 - team_a_control_pct:4.1f}%"
                if team_a_control_pct is not None
                else f"Pitch Control  {ta}: -- | {tb}: --"
            )
            poss_txt = (
                f"Possession     {ta}: {team_a_possession_pct:4.1f}% | {tb}: {100.0 - team_a_possession_pct:4.1f}%"
                if team_a_possession_pct is not None
                else f"Possession     {ta}: -- | {tb}: --"
            )
            cv2.putText(scene, ctrl_txt, (x0 + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 215, 255), 1, cv2.LINE_AA)
            cv2.putText(scene, poss_txt, (x0 + 12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 255, 180), 1, cv2.LINE_AA)

        # Alpha-blend the 2D radar mini-map in the bottom-right corner
        ratio = min(0.34 * w / radar_img.shape[1], 0.36 * h / radar_img.shape[0], 1.0)
        rw = max(1, round(radar_img.shape[1] * ratio))
        rh = max(1, round(radar_img.shape[0] * ratio))
        small_radar = cv2.resize(radar_img, (rw, rh), interpolation=cv2.INTER_AREA)
        margin = min(14, max(0, min(w - rw, h - rh) // 2))
        y1, y2 = h - rh - margin, h - margin
        x1, x2 = w - rw - margin, w - margin
        roi = scene[y1:y2, x1:x2]
        cv2.addWeighted(small_radar, self.radar_opacity, roi, 1.0 - self.radar_opacity, 0, roi)
        cv2.rectangle(scene, (x1, y1), (x2 - 1, y2 - 1), (200, 215, 225), 1)
        return scene
