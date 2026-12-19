from __future__ import annotations

import subprocess
from pathlib import Path
import cv2
import numpy as np

from veil.models import TrackedBox


def _decode_frame_ffmpeg(video_path: str | Path, timestamp_s: float, max_width: int) -> np.ndarray | None:
    """
    Fast input-side FFmpeg keyframe seek (~50-350 ms even at 1:45:00 in 10-bit HEVC MKVs,
    and fully Unicode-safe on Windows paths like 'Anfänge').
    """
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, timestamp_s):.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        f"scale='min({max_width},iw)':-2",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-q:v",
        "4",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return None
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def extract_preview_frame(
    video_path: str | Path,
    timestamp_s: float,
    safe: bool = True,
    max_width: int = 640,
    boxes: list[TrackedBox] | None = None,
    orig_width: int | None = None,
) -> bytes:
    """
    Extract a single JPEG frame at timestamp_s using fast input-side FFmpeg seek
    (with OpenCV fallback). When safe=True (default), heavily blurs and dims the frame.
    """
    frame = _decode_frame_ffmpeg(video_path, timestamp_s, max_width=max_width)
    if frame is None and timestamp_s > 0:
        frame = _decode_frame_ffmpeg(video_path, 0.0, max_width=max_width)

    if frame is None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for thumbnail: {video_path}")
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_s) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
        finally:
            cap.release()

    if frame is None:
        raise RuntimeError(f"Could not decode frame at {timestamp_s:.2f}s")

    cur_h, cur_w = frame.shape[:2]
    if cur_w > max_width:
        scale_down = max_width / float(cur_w)
        frame = cv2.resize(frame, (max_width, max(1, int(cur_h * scale_down))), interpolation=cv2.INTER_AREA)
        cur_h, cur_w = frame.shape[:2]

    box_scale = (cur_w / float(orig_width)) if (orig_width and orig_width > 0) else 1.0

    if safe:
        k = max(31, (min(cur_h, cur_w) // 6) | 1)
        frame = cv2.GaussianBlur(frame, (k, k), 0)
        overlay = np.full_like(frame, (18, 15, 23), dtype=np.uint8)
        frame = cv2.addWeighted(frame, 0.52, overlay, 0.48, 0)

    if boxes:
        for b in boxes:
            x1 = int(b.x * box_scale)
            y1 = int(b.y * box_scale)
            x2 = int((b.x + b.w) * box_scale)
            y2 = int((b.y + b.h) * box_scale)
            color = (226, 158, 185) if safe else (120, 107, 217)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok_enc:
        raise RuntimeError("Failed to encode preview frame as JPEG")
    return buf.tobytes()
