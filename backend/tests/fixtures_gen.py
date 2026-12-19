from __future__ import annotations

import subprocess
from pathlib import Path
import cv2
import numpy as np


def generate_synthetic_fixture(out_dir: Path) -> tuple[Path, Path]:
    """
    Generate a lawful, non-explicit 12-second synthetic test video (640x360 @ 30fps,
    48kHz stereo audio) and matching SRT subtitle file for deterministic pipeline testing.

    Timeline:
      0.0s - 4.0s : Scene 1 (navy background). Moving magenta (#FF00FF) box from 1.0s to 3.0s.
      4.0s - 8.0s : Scene 2 (forest green background). Static magenta box from 5.0s to 7.0s.
      8.0s - 12.0s: Scene 3 (warm slate background). No markers.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_video = out_dir / "synthetic_raw.mp4"
    final_video = out_dir / "synthetic_test.mp4"
    srt_path = out_dir / "synthetic_test.srt"

    width, height, fps, duration_s = 640, 360, 30, 12
    total_frames = fps * duration_s

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_video), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Failed to open OpenCV VideoWriter for synthetic fixture")

    try:
        for i in range(total_frames):
            t = i / float(fps)
            if t < 4.0:
                bg = (75, 40, 25)  # BGR navy
            elif t < 8.0:
                bg = (35, 115, 45)  # BGR forest green
            else:
                bg = (40, 145, 200)  # BGR warm amber

            frame = np.full((height, width, 3), bg, dtype=np.uint8)

            # Subtle grid texture so blur differences are measurable
            frame[::24, :] = np.clip(frame[::24, :].astype(int) + 18, 0, 255).astype(np.uint8)
            frame[:, ::24] = np.clip(frame[:, ::24].astype(int) + 18, 0, 255).astype(np.uint8)

            # Scene 1 moving magenta marker: 1.0s .. 3.0s
            if 1.0 <= t <= 3.0:
                frac = (t - 1.0) / 2.0
                x = int(80 + frac * 260)
                y = int(110 + frac * 50)
                cv2.rectangle(frame, (x, y), (x + 120, y + 90), (255, 0, 255), -1)

            # Scene 2 static magenta marker: 5.0s .. 7.0s
            if 5.0 <= t <= 7.0:
                cv2.rectangle(frame, (260, 130), (380, 230), (255, 0, 255), -1)

            cv2.putText(
                frame,
                f"t={t:05.2f}s",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (235, 235, 235),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()

    # Mux H.264 video + 440Hz stereo audio with FFmpeg
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_video),
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration_s}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ac",
        "2",
        "-b:a",
        "128k",
        "-shortest",
        str(final_video),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to mux synthetic fixture: {proc.stderr[-800:]}")
    raw_video.unlink(missing_ok=True)

    srt_content = """1
00:00:00,500 --> 00:00:02,500
Hello world, everything is calm here.

2
00:00:03,000 --> 00:00:04,500
What the damn fudgecracker is going on?

3
00:00:05,200 --> 00:00:06,800
This line falls inside the second scene marker.

4
00:00:08,500 --> 00:00:10,500
After the cut, timestamps must shift cleanly.
"""
    srt_path.write_text(srt_content, encoding="utf-8")
    return final_video, srt_path
