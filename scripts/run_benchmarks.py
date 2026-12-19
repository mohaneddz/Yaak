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

from tests.fixtures_gen import generate_synthetic_fixture
from veil.db import Database
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.scene_detect import detect_scene_boundaries
from veil.export.renderer import render_filtered_export
from veil.media.probe import probe_media
from veil.models import AnalysisRequest, MediaItem, PolicyAction, PolicyRecord, PolicyRule
from veil.policy.manifest import compile_edit_manifest
from veil.processing.runner import run_analysis


def _generate_long_720p_fixture(out_dir: Path, duration_s: int = 90) -> tuple[Path, Path]:
    """Generate a 90s 1280x720 @ 30fps lawful synthetic clip with 15 moving markers + 6 profanity cues."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "long_raw.mp4"
    final = out_dir / "long_720p.mp4"
    srt = out_dir / "long_720p.srt"

    w, h, fps = 1280, 720, 30
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for i in range(duration_s * fps):
            t = i / float(fps)
            scene_idx = int(t // 15) % 3
            bg = [(65, 38, 25), (32, 95, 42), (42, 115, 165)][scene_idx]
            frame = np.full((h, w, 3), bg, dtype=np.uint8)
            # 15 moving marker intervals: every 6s for 1.8s (1.0..2.8, 7.0..8.8, ...)
            slot = int(t // 6)
            local_t = t - slot * 6
            if 1.0 <= local_t <= 2.8:
                frac = (local_t - 1.0) / 1.8
                x = int(120 + frac * 640)
                y = int(180 + (slot % 3) * 110)
                cv2.rectangle(frame, (x, y), (x + 180, y + 140), (255, 0, 255), -1)
            writer.write(frame)
    finally:
        writer.release()

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(raw),
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration_s}",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2", "-b:a", "128k", "-shortest", str(final),
        ],
        check=True,
    )
    raw.unlink(missing_ok=True)

    cues = []
    for k in range(6):
        s = k * 14 + 3
        e = s + 2
        cues.append(f"{k + 1}\n00:{s // 60:02d}:{s % 60:02d},000 --> 00:{e // 60:02d}:{e % 60:02d},000\nSample bleepword cue {k + 1}.\n")
    srt.write_text("\n".join(cues), encoding="utf-8")
    return final, srt


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="veil_bench_") as tmp:
        tmp_path = Path(tmp)
        short_vid, short_srt = generate_synthetic_fixture(tmp_path / "short")

        # --- 1. Short clip (12s 360p) stage-by-stage profile ---
        t0 = time.perf_counter()
        probe = probe_media(short_vid)
        probe_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        scenes = detect_scene_boundaries(short_vid)
        scene_ms = (time.perf_counter() - t0) * 1000.0

        nudenet = NudeNetAdapter()
        cap = cv2.VideoCapture(str(short_vid))
        frames = [cap.read()[1] for _ in range(60)]
        cap.release()
        frames = [f for f in frames if f is not None]

        nudenet.detect_frame(frames[0], 0.0, 0)
        t0 = time.perf_counter()
        fp_count = sum(len(nudenet.detect_frame(fr, idx / 30.0, idx, 0.35)) for idx, fr in enumerate(frames))
        nudenet_s = time.perf_counter() - t0

        db = Database(db_path=tmp_path / "bench.db")
        media = db.upsert_media(
            MediaItem(
                id="bench-short",
                file_path=probe.file_path,
                filename=probe.filename,
                fingerprint=probe.fingerprint,
                file_size_bytes=probe.file_size_bytes,
                duration_s=probe.duration_s,
                width=probe.width,
                height=probe.height,
                fps=probe.fps,
                video_codec=probe.video_codec,
                audio_codec=probe.audio_codec,
                has_audio=probe.has_audio,
                audio_stream_count=probe.audio_stream_count,
                audio_sample_rate=probe.audio_sample_rate,
                audio_channels=probe.audio_channels,
                subtitle_path=str(short_srt),
                scene_boundaries=scenes,
                created_at="2026-01-01T00:00:00Z",
            )
        )

        short_stages: dict[str, float] = {}
        req = AnalysisRequest(
            detector_ids=["synthetic_marker", "subtitle_profanity"],
            sample_fps=4.0,
            min_confidence=0.5,
            max_gap_s=0.8,
            pad_s=0.05,
        )
        runs_cold, events = run_analysis(db, media, req, stage_timings=short_stages)
        t0 = time.perf_counter()
        runs_warm, _ = run_analysis(db, media, req)
        cache_hit_ms = (time.perf_counter() - t0) * 1000.0

        markers = [e for e in events if e.category == "test_marker"]
        db.update_event(markers[1].id, category="skip_zone")
        events = db.list_events(media.id)

        policy = PolicyRecord(
            id="bench",
            name="Benchmark Policy",
            rules={
                "test_marker": PolicyRule(category="test_marker", action=PolicyAction.BLUR_REGION, padding_s=0.0),
                "skip_zone": PolicyRule(category="skip_zone", action=PolicyAction.SKIP_INTERVAL, padding_s=0.0),
                "profanity": PolicyRule(category="profanity", action=PolicyAction.MUTE_AUDIO, padding_s=0.0),
            },
            updated_at="2026-01-01T00:00:00Z",
        )
        manifest = compile_edit_manifest(media, events, policy, runs=runs_cold)
        short_exp_cpu = render_filtered_export(media, manifest, output_dir=tmp_path / "exp_short_cpu", prefer_nvenc=False)
        short_exp_nvenc = render_filtered_export(media, manifest, output_dir=tmp_path / "exp_short_nvenc", prefer_nvenc=True)

        # --- 2. Long clip (90s 720p, 15 moving visual events + 6 audio events) ---
        long_vid, long_srt = _generate_long_720p_fixture(tmp_path / "long", duration_s=90)
        lp = probe_media(long_vid)
        long_media = db.upsert_media(
            MediaItem(
                id="bench-long",
                file_path=lp.file_path,
                filename=lp.filename,
                fingerprint=lp.fingerprint,
                file_size_bytes=lp.file_size_bytes,
                duration_s=lp.duration_s,
                width=lp.width,
                height=lp.height,
                fps=lp.fps,
                video_codec=lp.video_codec,
                audio_codec=lp.audio_codec,
                has_audio=lp.has_audio,
                audio_stream_count=lp.audio_stream_count,
                audio_sample_rate=lp.audio_sample_rate,
                audio_channels=lp.audio_channels,
                subtitle_path=str(long_srt),
                scene_boundaries=[],
                created_at="2026-01-01T00:00:00Z",
            )
        )
        long_stages: dict[str, float] = {}
        long_runs, long_events = run_analysis(
            db,
            long_media,
            AnalysisRequest(
                detector_ids=["synthetic_marker", "subtitle_profanity"],
                sample_fps=2.0,
                min_confidence=0.5,
                max_gap_s=0.6,
                pad_s=0.1,
            ),
            stage_timings=long_stages,
        )
        long_manifest = compile_edit_manifest(long_media, long_events, policy, runs=long_runs)
        long_exp_cpu = render_filtered_export(long_media, long_manifest, output_dir=tmp_path / "exp_long_cpu", prefer_nvenc=False)
        long_exp_nvenc = render_filtered_export(long_media, long_manifest, output_dir=tmp_path / "exp_long_nvenc", prefer_nvenc=True)

        report = {
            "nudenet": {
                "providers": nudenet.info().providers,
                "frames": len(frames),
                "throughput_fps": round(len(frames) / nudenet_s, 2),
                "ms_per_frame": round((nudenet_s / len(frames)) * 1000.0, 2),
                "synthetic_false_positives": fp_count,
            },
            "short_12s_360p": {
                "probe_ms": round(probe_ms, 2),
                "scene_detect_ms": round(scene_ms, 2),
                "stages_ms": short_stages,
                "cache_hit_ms": round(cache_hit_ms, 2),
                "cache_hit_confirmed": all(r.cached for r in runs_warm),
                "export_cpu_s": short_exp_cpu.render_time_s,
                "export_nvenc_s": short_exp_nvenc.render_time_s,
                "render_mode": short_exp_cpu.render_mode,
                "expected_duration_s": short_exp_cpu.expected_duration_s,
                "actual_video_duration_s": short_exp_cpu.actual_video_duration_s,
                "av_sync_drift_ms": short_exp_cpu.av_sync_drift_ms,
            },
            "long_90s_720p": {
                "events_detected": len(long_events),
                "visual_ops": len(long_manifest.visual_ops),
                "audio_ops": len(long_manifest.audio_ops),
                "stages_ms": long_stages,
                "export_cpu_s": long_exp_cpu.render_time_s,
                "export_nvenc_s": long_exp_nvenc.render_time_s,
                "render_mode": long_exp_cpu.render_mode,
                "av_sync_drift_ms": long_exp_cpu.av_sync_drift_ms,
            },
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
