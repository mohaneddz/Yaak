from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.synthetic_adapter import SyntheticMarkerDetector
from veil.evaluation import GroundTruthAnnotation, evaluate_predictions_against_annotations
from veil.media.probe import probe_media
from veil.processing.merger import merge_visual_detections
from veil.processing.runner import _scan_video_ffmpeg_pipe


def _make_phase_shifted_fixture(out_path: Path, event_dur_s: float, phase_offset_s: float, duration_s: int = 12) -> tuple[Path, list[GroundTruthAnnotation]]:
    """
    Create a 12s 640x360 @ 30fps HEVC 10-bit MKV with 3 short markers of duration
    `event_dur_s` shifted by `phase_offset_s` relative to integer seconds.
    """
    raw = out_path.with_suffix(".raw.mp4")
    w, h, fps = 640, 360, 30
    gts = [
        GroundTruthAnnotation("test_marker", round(2.0 + phase_offset_s, 3), round(2.0 + phase_offset_s + event_dur_s, 3)),
        GroundTruthAnnotation("test_marker", round(5.0 + phase_offset_s, 3), round(5.0 + phase_offset_s + event_dur_s, 3)),
        GroundTruthAnnotation("test_marker", round(8.0 + phase_offset_s, 3), round(8.0 + phase_offset_s + event_dur_s, 3)),
    ]
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for i in range(duration_s * fps):
            t = i / float(fps)
            frame = np.full((h, w, 3), (45, 35, 30), dtype=np.uint8)
            for gt in gts:
                if gt.start_s <= t <= gt.end_s:
                    cv2.rectangle(frame, (220, 110), (380, 230), (255, 0, 255), -1)
            writer.write(frame)
    finally:
        writer.release()

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-r", str(fps), "-i", str(raw),
            "-c:v", "libx265", "-preset", "ultrafast",
            "-x265-params", "bframes=4:keyint=60:log-level=error",
            "-pix_fmt", "yuv420p10le",
            "-t", str(duration_s), str(out_path),
        ],
        check=True,
    )
    raw.unlink(missing_ok=True)
    return out_path, gts


def _scan_clip(mkv: Path, duration_s: float, sample_fps: float, skip_noref: bool):
    det = SyntheticMarkerDetector(min_area_px=120)
    cmd = ["ffmpeg", "-v", "error"]
    if skip_noref:
        cmd.extend(["-skip_frame", "noref"])
    cmd.extend([
        "-threads", "0", "-i", str(mkv), "-an", "-sn",
        "-vf", f"fps={sample_fps:.4f},scale=320:180",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ])
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    frame_bytes = 320 * 180 * 3
    raw_dets = []
    idx = 0
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        fr = np.frombuffer(buf, dtype=np.uint8).reshape((180, 320, 3)).copy()
        ts = round(min(duration_s, (idx + 0.5) / sample_fps), 3)
        dets = det.detect_frame(fr, ts, idx, min_confidence=0.5)
        raw_dets.extend(dets)
        idx += 1
    proc.stdout.close()
    proc.wait()
    return merge_visual_detections(
        raw_dets, "m", "r", "synthetic_marker", duration_s, 640, 360,
        sample_fps=sample_fps, min_confidence=0.5, max_gap_s=0.6, pad_s=0.05,
    )


def main() -> None:
    phase_offsets = [0.0, 0.1, 0.2, 0.3, 0.4]
    event_durations = [0.25, 0.40]
    configs = [
        ("fast_1fps_noref", 1.0, True),
        ("thorough_2fps_full", 2.0, False),
        ("high_freq_4fps_full", 4.0, False),
    ]

    summary = {}
    with tempfile.TemporaryDirectory(prefix="veil_phase_") as tmp:
        tmp_path = Path(tmp)
        for dur in event_durations:
            dur_key = f"flash_{int(dur * 1000)}ms"
            summary[dur_key] = {}
            fixtures = []
            for ph in phase_offsets:
                mkv, gts = _make_phase_shifted_fixture(tmp_path / f"ph_{int(dur*1000)}_{int(ph*1000)}.mkv", dur, ph)
                fixtures.append((ph, mkv, gts))

            for cfg_name, fps, skip_nr in configs:
                recalls = []
                covs = []
                worst_missed = 0
                for ph, mkv, gts in fixtures:
                    evs = _scan_clip(mkv, 12.0, fps, skip_nr)
                    rep = evaluate_predictions_against_annotations(evs, gts, 12.0, iou_match_threshold=0.1)["per_category"]["test_marker"]
                    recalls.append(rep["recall"])
                    covs.append(rep["temporal_coverage"])
                    worst_missed = max(worst_missed, rep["fn"])
                summary[dur_key][cfg_name] = {
                    "mean_recall": round(sum(recalls) / len(recalls), 4),
                    "min_recall_worst_phase": round(min(recalls), 4),
                    "max_recall_best_phase": round(max(recalls), 4),
                    "mean_temporal_coverage": round(sum(covs) / len(covs), 4),
                    "worst_phase_missed_of_3": worst_missed,
                }

    # Also benchmark High-Frequency (4 fps full decode) on real 1080p HEVC MKV (180s slice)
    real_mkv = Path(r"D:\Videos\Series & Movies\S02\Dark.S02E01.Anfänge.und.Enden.DUAL-AUDIO.GER-ENG.1080p.10bit.WEBRip.6CH.x265.HEVC-PSA.mkv")
    real_hf = None
    if real_mkv.exists():
        from veil.models import MediaItem
        p = probe_media(real_mkv)
        media = MediaItem(
            id="hf-bench", file_path=p.file_path, filename=p.filename, fingerprint=p.fingerprint,
            file_size_bytes=p.file_size_bytes, duration_s=p.duration_s, width=p.width, height=p.height,
            fps=p.fps, video_codec=p.video_codec, audio_codec=p.audio_codec, has_audio=p.has_audio,
            audio_stream_count=p.audio_stream_count, audio_sample_rate=p.audio_sample_rate,
            audio_channels=p.audio_channels, browser_compatible=p.browser_compatible,
            embedded_subtitle_count=len(p.embedded_subtitles), created_at="2026-01-01T00:00:00Z",
        )
        nudenet = NudeNetAdapter()
        t0 = time.perf_counter()
        raw_dets, n_frames, _, _, _, prof = _scan_video_ffmpeg_pipe(
            media=media, detector=nudenet, sample_fps=4.0, min_confidence=0.35,
            skip_frame_noref=False, start_s=0.0, end_s=180.0,
        )
        dt = time.perf_counter() - t0
        rt_x = 180.0 / max(0.001, dt)
        real_hf = {
            "filename": p.filename,
            "mode": "high_frequency (4.0 fps full decode)",
            "decode_backend": prof["decode_backend"],
            "frames": n_frames,
            "decode_ms": prof["decode_ms"],
            "inference_ms": prof["inference_ms"],
            "total_180s_slice_s": round(dt, 2),
            "speed_vs_realtime": round(rt_x, 1),
            "est_full_54m_episode_s": round(p.duration_s / rt_x, 1),
        }

    print(json.dumps({"phase_offset_study": summary, "real_1080p_high_freq": real_hf}, indent=2))


if __name__ == "__main__":
    main()
