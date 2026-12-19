from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from tests.fixtures_gen import generate_synthetic_fixture
from veil.db import Database
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.scene_detect import detect_scene_boundaries
from veil.detectors.subtitle_profanity import SubtitleProfanityDetector
from veil.detectors.synthetic_adapter import SyntheticMarkerDetector
from veil.export.renderer import render_filtered_export
from veil.media.probe import probe_media
from veil.models import AnalysisRequest, MediaItem, PolicyAction, PolicyRecord, PolicyRule
from veil.policy.manifest import compile_edit_manifest
from veil.processing.runner import run_analysis


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="veil_bench_") as tmp:
        tmp_path = Path(tmp)
        video_path, srt_path = generate_synthetic_fixture(tmp_path / "fixtures")

        # 1. Probe + scene detect
        t0 = time.perf_counter()
        probe = probe_media(video_path)
        probe_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        scenes = detect_scene_boundaries(video_path)
        scene_ms = (time.perf_counter() - t0) * 1000.0

        # 2. NudeNet 320n throughput on 60 decoded frames
        nudenet = NudeNetAdapter()
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        for _ in range(60):
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()

        # Warmup
        nudenet.detect_frame(frames[0], 0.0, 0)
        t0 = time.perf_counter()
        fp_count = 0
        for idx, fr in enumerate(frames):
            dets = nudenet.detect_frame(fr, idx / 30.0, idx, min_confidence=0.35)
            fp_count += len(dets)
        nudenet_s = time.perf_counter() - t0
        nudenet_fps = len(frames) / nudenet_s

        # 3. End-to-end synthetic analysis + cache hit + export
        db = Database(db_path=tmp_path / "bench.db")
        media = db.upsert_media(
            MediaItem(
                id="bench-media",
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
                audio_sample_rate=probe.audio_sample_rate,
                audio_channels=probe.audio_channels,
                subtitle_path=str(srt_path),
                scene_boundaries=scenes,
                created_at="2026-01-01T00:00:00Z",
            )
        )

        req = AnalysisRequest(
            detector_ids=["synthetic_marker", "subtitle_profanity"],
            sample_fps=4.0,
            min_confidence=0.5,
            max_gap_s=0.8,
            pad_s=0.05,
        )
        runs_cold, events = run_analysis(db, media, req)
        t0 = time.perf_counter()
        runs_warm, _ = run_analysis(db, media, req)
        cache_hit_ms = (time.perf_counter() - t0) * 1000.0

        # Re-tag second marker as skip_zone for combined export benchmark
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
        manifest = compile_edit_manifest(media, events, policy)
        export_res = render_filtered_export(media, manifest, output_dir=tmp_path / "exports")

        report = {
            "nudenet_providers": nudenet.info().providers,
            "nudenet_frames_benchmarked": len(frames),
            "nudenet_throughput_fps": round(nudenet_fps, 2),
            "nudenet_ms_per_frame": round((nudenet_s / len(frames)) * 1000.0, 2),
            "nudenet_synthetic_false_positives": fp_count,
            "probe_ms": round(probe_ms, 2),
            "scene_detect_ms": round(scene_ms, 2),
            "scenes_detected": scenes,
            "synthetic_analysis_cold_ms": round(sum(r.duration_ms for r in runs_cold), 2),
            "analysis_cache_hit_ms": round(cache_hit_ms, 2),
            "cache_hit_confirmed": all(r.cached for r in runs_warm),
            "export_render_time_s": export_res.render_time_s,
            "export_expected_duration_s": export_res.expected_duration_s,
            "export_actual_video_duration_s": export_res.actual_video_duration_s,
            "export_actual_audio_duration_s": export_res.actual_audio_duration_s,
            "export_av_sync_drift_ms": export_res.av_sync_drift_ms,
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
