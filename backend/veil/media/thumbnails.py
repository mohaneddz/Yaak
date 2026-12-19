from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from veil.models import TrackedBox


def extract_preview_frame(
    video_path: str | Path,
    timestamp_s: float,
    safe: bool = True,
    max_width: int = 640,
    boxes: list[TrackedBox] | None = None,
) -> bytes:
    """
    Extract a single JPEG frame at timestamp_s.
    When safe=True (the default), heavily blurs and dims the frame so sensitive
    content is never displayed accidentally without explicit user reveal.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for thumbnail: {video_path}")

    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_s) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not decode frame at {timestamp_s:.2f}s")
    finally:
        cap.release()

    orig_h, orig_w = frame.shape[:2]
    scale = 1.0
    if orig_w > max_width:
        scale = max_width / float(orig_w)
        frame = cv2.resize(frame, (max_width, max(1, int(orig_h * scale))), interpolation=cv2.INTER_AREA)

    if safe:
        # Heavy Gaussian blur + dim overlay for safe-by-default preview
        k = max(31, (min(frame.shape[:2]) // 6) | 1)
        frame = cv2.GaussianBlur(frame, (k, k), 0)
        overlay = np.full_like(frame, (22, 24, 30), dtype=np.uint8)
        frame = cv2.addWeighted(frame, 0.55, overlay, 0.45, 0)

    if boxes:
        for b in boxes:
            x1 = int(b.x * scale)
            y1 = int(b.y * scale)
            x2 = int((b.x + b.w) * scale)
            y2 = int((b.y + b.h) * scale)
            color = (0, 180, 255) if safe else (60, 80, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok_enc:
        raise RuntimeError("Failed to encode preview frame as JPEG")
    return buf.tobytes()
