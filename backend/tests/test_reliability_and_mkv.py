from __future__ import annotations

import subprocess
import threading
from pathlib import Path
import cv2
import numpy as np
import pysubs2
from fastapi.testclient import TestClient

from veil.db import Database
from veil.evaluation import GroundTruthAnnotation, evaluate_predictions_against_annotations
from veil.export.renderer import render_filtered_export
from veil.main import create_app
from veil.media.probe import compute_file_fingerprint, probe_media
from veil.models import (
    AnalysisMode,
    AnalysisRequest,
    PolicyAction,
    PolicyRecord,
    PolicyRule,
    ReviewStatus,
)
from veil.policy.manifest import compile_edit_manifest, compute_coverage_report
from veil.processing.runner import resolve_analysis_mode, run_analysis


def _generate_10bit_hevc_dual_audio_mkv(out_path: Path, duration_s: int = 14) -> Path:
    """
    Create a lawful 14s 640x360 @ 24fps 10-bit HEVC MKV with B-frames (bframes=4),
    2 audio streams (440Hz ger + 660Hz eng), and 1 embedded SRT subtitle track.

    Events:
      - 1.2s .. 1.55s: 0.35s short magenta flash
      - 4.0s .. 6.5s : 2.50s moving magenta marker
      - 9.0s .. 11.0s: 2.00s static magenta marker (to test skipping)
    """
    raw = out_path.with_suffix(".raw.mp4")
    srt = out_path.with_suffix(".srt")
    w, h, fps = 640, 360, 24

    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for i in range(duration_s * fps):
            t = i / float(fps)
            bg = (55, 35, 25) if t < 7.5 else (32, 92, 42)
            frame = np.full((h, w, 3), bg, dtype=np.uint8)
            if 1.2 <= t <= 1.55:
                cv2.rectangle(frame, (220, 110), (380, 230), (255, 0, 255), -1)
            if 4.0 <= t <= 6.5:
                x = int(80 + ((t - 4.0) / 2.5) * 260)
                cv2.rectangle(frame, (x, 120), (x + 120, 220), (255, 0, 255), -1)
            if 9.0 <= t <= 11.0:
                cv2.rectangle(frame, (250, 110), (390, 230), (255, 0, 255), -1)
            writer.write(frame)
    finally:
        writer.release()

    srt.write_text(
        "1\n00:00:02,000 --> 00:00:03,400\nThis embedded line has bleepword inside.\n\n"
        "2\n00:00:09,300 --> 00:00:10,600\nLine inside skipped interval.\n\n"
        "3\n00:00:12,000 --> 00:00:13,500\nClosing line shifted after cut.\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-r", str(fps), "-i", str(raw),
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration_s}",
            "-f", "lavfi", "-i", f"sine=frequency=660:sample_rate=48000:duration={duration_s}",
            "-i", str(srt),
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0", "-map", "3:s:0",
            "-c:v", "libx265", "-preset", "ultrafast",
            "-x265-params", "bframes=4:keyint=48:log-level=error",
            "-pix_fmt", "yuv420p10le",
            "-c:a", "aac", "-ac", "2", "-b:a", "128k",
            "-c:s", "srt",
            "-metadata:s:a:0", "language=ger",
            "-metadata:s:a:1", "language=eng",
            "-metadata:s:s:0", "language=eng",
            "-t", str(duration_s), str(out_path),
        ],
        check=True,
    )
    raw.unlink(missing_ok=True)
    srt.unlink(missing_ok=True)
    return out_path


def test_analysis_mode_presets_and_cache_isolation():
    fast = resolve_analysis_mode(AnalysisRequest(analysis_mode=AnalysisMode.FAST))
    bal = resolve_analysis_mode(AnalysisRequest(analysis_mode=AnalysisMode.BALANCED))
    thor = resolve_analysis_mode(AnalysisRequest(analysis_mode=AnalysisMode.THOROUGH))

    assert fast.sample_fps == 1.0 and fast.skip_frame_noref is True and fast.adaptive_refine is False
    assert bal.sample_fps == 2.0 and bal.skip_frame_noref is True and bal.adaptive_refine is True
    assert thor.sample_fps == 2.0 and thor.skip_frame_noref is False and thor.adaptive_refine is True


def test_mkv_10bit_hevc_dual_audio_embedded_subs_seek_modes_and_export(tmp_path):
    mkv = _generate_10bit_hevc_dual_audio_mkv(tmp_path / "episode_10bit.mkv", duration_s=14)
    orig_fp = compute_file_fingerprint(mkv)

    db = Database(db_path=tmp_path / "mkv.db")
    app = create_app(db=db)
    client = TestClient(app)

    # 1. Instant ingest without blocking scene detect
    ing = client.post("/api/media/ingest", json={"file_path": str(mkv)})
    assert ing.status_code == 200, ing.text
    media_json = ing.json()
    assert media_json["browser_compatible"] is False
    assert media_json["audio_stream_count"] == 2
    assert media_json["embedded_subtitle_count"] == 1
    assert media_json["subtitle_path"] is None
    media_id = media_json["id"]

    # 2. Verify live fMP4 MKV streaming + seeking + multi-audio track selection
    for audio_idx in (0, 1):
        with client.stream(
            "GET", f"/api/media/{media_id}/stream?start=4.0&audio_stream={audio_idx}"
        ) as resp:
            assert resp.status_code == 200
            assert "video/mp4" in resp.headers.get("content-type", "")
            first_chunk = b""
            for chunk in resp.iter_bytes(chunk_size=16384):
                first_chunk += chunk
                if len(first_chunk) >= 4096:
                    break
            assert b"ftyp" in first_chunk

    # 3. Run Fast mode -> Balanced mode -> Thorough mode; verify mode-isolated caching
    media = db.get_media(media_id)
    assert media is not None

    fast_runs, _ = run_analysis(
        db,
        media,
        AnalysisRequest(
            detector_ids=["synthetic_marker", "subtitle_profanity"],
            analysis_mode=AnalysisMode.FAST,
            min_confidence=0.5,
        ),
    )
    assert any(r.detector_id == "subtitle_profanity" for r in fast_runs)
    # Embedded SRT was auto-extracted and attached!
    media = db.get_media(media_id)
    assert media is not None and media.subtitle_path is not None

    # Thorough mode (full decode + 6fps edge refinement) must NOT hit Fast cache and must catch all 3 events incl. 0.35s flash
    thor_stages: dict = {}
    thor_runs, thor_events = run_analysis(
        db,
        media,
        AnalysisRequest(
            detector_ids=["synthetic_marker"],
            analysis_mode=AnalysisMode.THOROUGH,
            min_confidence=0.5,
            pad_s=0.1,
        ),
        stage_timings=thor_stages,
    )
    assert thor_runs[0].cached is False
    assert thor_stages["mode"] == "thorough"
    assert thor_stages["decode_backend"].endswith("_full")

    markers = [e for e in thor_events if e.category == "test_marker"]
    gt = [
        GroundTruthAnnotation("test_marker", 1.2, 1.55),
        GroundTruthAnnotation("test_marker", 4.0, 6.5),
        GroundTruthAnnotation("test_marker", 9.0, 11.0),
    ]
    eval_rep = evaluate_predictions_against_annotations(markers, gt, media.duration_s, iou_match_threshold=0.2)
    assert eval_rep["per_category"]["test_marker"]["recall"] == 1.0
    assert eval_rep["per_category"]["test_marker"]["temporal_coverage"] >= 0.95

    # 4. Export MKV with visual cover + audio mute + interval skip -> preserve 2 audio streams + remap extracted SRT
    db.update_event(markers[-1].id, category="skip_zone", review_status=ReviewStatus.CONFIRMED)
    all_events = db.list_events(media_id)
    policy = PolicyRecord(
        id="mkv_pol",
        name="MKV Verification Policy",
        rules={
            "test_marker": PolicyRule(category="test_marker", action=PolicyAction.COVER_REGION, min_confidence=0.5, padding_s=0.05),
            "skip_zone": PolicyRule(category="skip_zone", action=PolicyAction.SKIP_INTERVAL, min_confidence=0.5, padding_s=0.0),
            "profanity": PolicyRule(category="profanity", action=PolicyAction.MUTE_AUDIO, min_confidence=0.5, padding_s=0.0),
        },
        updated_at="2026-01-01T00:00:00Z",
    )
    manifest = compile_edit_manifest(media, all_events, policy, runs=db.list_runs_for_media(media_id))
    res = render_filtered_export(media, manifest, output_dir=tmp_path / "exports")

    out_probe = probe_media(res.output_video_path)
    assert out_probe.audio_stream_count == 2
    assert res.av_sync_drift_ms is not None and res.av_sync_drift_ms < 80.0
    assert res.output_subtitle_path is not None
    remapped = pysubs2.load(res.output_subtitle_path, encoding="utf-8")
    assert not any("skipped interval" in line.text for line in remapped)
    closing = next(line for line in remapped if "Closing line" in line.text)
    assert closing.start / 1000.0 < 10.5  # shifted earlier by ~2.0s skip

    # Original MKV never touched
    assert compute_file_fingerprint(mkv) == orig_fp


def test_mid_stream_cancellation_marks_remaining_timeline_unanalyzed(tmp_path):
    mkv = _generate_10bit_hevc_dual_audio_mkv(tmp_path / "cancel_mkv.mkv", duration_s=10)
    db = Database(db_path=tmp_path / "cancel.db")
    app = create_app(db=db)
    client = TestClient(app)

    ing = client.post("/api/media/ingest", json={"file_path": str(mkv)}).json()
    media = db.get_media(ing["id"])
    assert media is not None

    cancel_ev = threading.Event()
    # Cancel shortly after scan begins
    timer = threading.Timer(0.15, cancel_ev.set)
    timer.start()
    try:
        runs, events = run_analysis(
            db,
            media,
            AnalysisRequest(
                detector_ids=["nudenet_320n"],
                analysis_mode=AnalysisMode.THOROUGH,
                sample_fps=8.0,  # 80 frames so 0.15s lands mid-stream
                adaptive_refine=False,
            ),
            cancel_event=cancel_ev,
        )
    finally:
        timer.cancel()

    assert len(runs) == 1
    assert runs[0].status == "cancelled"
    cov = compute_coverage_report(media, runs, events)
    assert cov.fully_analyzed is False
    assert len(cov.unanalyzed_intervals) >= 1
    assert cov.unanalyzed_intervals[-1].end_s >= media.duration_s - 0.1
