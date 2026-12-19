from __future__ import annotations

import subprocess
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient

from veil.db import Database
from veil.evaluation import GroundTruthAnnotation, evaluate_predictions_against_annotations
from veil.main import create_app
from veil.media.probe import compute_file_fingerprint
from veil.models import AnalysisMode, AnalysisRequest, PolicyAction, PolicyRecord, PolicyRule
from veil.processing.runner import resolve_analysis_mode, run_analysis


def _make_short_flash_clip(out_path: Path, phase_s: float = 0.2) -> tuple[Path, list[GroundTruthAnnotation]]:
    raw = out_path.with_suffix(".raw.mp4")
    w, h, fps, dur = 320, 180, 30, 8
    gts = [
        GroundTruthAnnotation("test_marker", round(1.5 + phase_s, 3), round(1.8 + phase_s, 3)),
        GroundTruthAnnotation("test_marker", round(4.5 + phase_s, 3), round(4.8 + phase_s, 3)),
    ]
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for i in range(dur * fps):
            t = i / float(fps)
            frame = np.full((h, w, 3), (38, 32, 46), dtype=np.uint8)
            for g in gts:
                if g.start_s <= t <= g.end_s:
                    cv2.rectangle(frame, (100, 45), (220, 135), (255, 0, 255), -1)
            writer.write(frame)
    finally:
        writer.release()

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-r", str(fps), "-i", str(raw),
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2", "-t", str(dur), str(out_path),
        ],
        check=True,
    )
    raw.unlink(missing_ok=True)
    return out_path, gts


def test_thorough_is_default_and_high_frequency_preset():
    default_req = AnalysisRequest()
    assert default_req.analysis_mode == AnalysisMode.THOROUGH

    hf = resolve_analysis_mode(AnalysisRequest(analysis_mode=AnalysisMode.HIGH_FREQUENCY))
    assert hf.sample_fps == 4.0
    assert hf.skip_frame_noref is False
    assert hf.adaptive_refine is True
    assert hf.refine_fps == 8.0


def test_high_frequency_phase_shifted_short_flashes_and_honest_coverage(tmp_path):
    vid, gts = _make_short_flash_clip(tmp_path / "phase_flash.mp4", phase_s=0.2)
    db = Database(tmp_path / "phase.db")
    app = create_app(db=db)
    client = TestClient(app)

    ing = client.post("/api/media/ingest", json={"file_path": str(vid)}).json()
    media_id = ing["id"]

    # Before analysis, coverage must honestly state unverified
    cov_before = client.get(f"/api/media/{media_id}/coverage").json()
    assert cov_before["fully_analyzed"] is False
    assert "unverified" in cov_before["coverage_summary"].lower()

    # Run High-Frequency (4 fps full decode) -> catches both 300ms phase-shifted flashes
    media = db.get_media(media_id)
    assert media is not None
    runs, events = run_analysis(
        db,
        media,
        AnalysisRequest(
            detector_ids=["synthetic_marker"],
            analysis_mode=AnalysisMode.HIGH_FREQUENCY,
            min_confidence=0.5,
            pad_s=0.05,
        ),
    )
    assert runs[0].status == "completed"
    rep = evaluate_predictions_against_annotations(events, gts, media.duration_s, iou_match_threshold=0.15)
    assert rep["per_category"]["test_marker"]["recall"] == 1.0

    cov_after = client.get(f"/api/media/{media_id}/coverage").json()
    assert cov_after["fully_analyzed"] is True
    assert cov_after["max_sample_fps"] == 4.0
    assert "not guaranteed" in cov_after["coverage_summary"].lower()


def test_strict_prerendered_filtered_cache_range_stream_and_invalidation(tmp_path):
    vid, _ = _make_short_flash_clip(tmp_path / "strict_clip.mp4", phase_s=0.1)
    orig_fp = compute_file_fingerprint(vid)

    db = Database(tmp_path / "strict.db")
    app = create_app(db=db)
    client = TestClient(app)

    # Diagnostics endpoint
    diag = client.get("/api/system/diagnostics").json()
    assert diag["all_required_ok"] is True
    assert any(c["name"] == "ffmpeg" and c["ok"] for c in diag["checks"])

    ing = client.post("/api/media/ingest", json={"file_path": str(vid)}).json()
    media_id = ing["id"]
    client.post(
        f"/api/media/{media_id}/analyze",
        json={"detector_ids": ["synthetic_marker"], "analysis_mode": "high_frequency", "min_confidence": 0.5},
    )

    # 1. Not prepared yet
    st0 = client.get(f"/api/media/{media_id}/filtered-status?policy_id=default").json()
    assert st0["ready"] is False

    # 2. Prepare strict pre-rendered copy
    prep1 = client.post(f"/api/media/{media_id}/prepare-filtered?policy_id=default").json()
    assert prep1["ready"] is True
    assert prep1["cached"] is False
    hash1 = prep1["manifest_hash"]

    # 3. Second prepare is an instant cache hit
    prep2 = client.post(f"/api/media/{media_id}/prepare-filtered?policy_id=default").json()
    assert prep2["ready"] is True
    assert prep2["cached"] is True
    assert prep2["manifest_hash"] == hash1

    # 4. Stream strict filtered copy with HTTP 206 Range request
    r = client.get(
        f"/api/media/{media_id}/filtered-stream?policy_id=default",
        headers={"Range": "bytes=0-1023"},
    )
    assert r.status_code == 206
    assert len(r.content) == 1024

    # 5. Changing policy invalidates cache hash cleanly
    new_pol = PolicyRecord(
        id="default",
        name="Opaque Strict",
        rules={
            "test_marker": PolicyRule(category="test_marker", action=PolicyAction.COVER_REGION, min_confidence=0.5)
        },
        updated_at="2026-01-01T00:00:00Z",
    )
    db.save_policy(new_pol)
    st_after = client.get(f"/api/media/{media_id}/filtered-status?policy_id=default").json()
    assert st_after["manifest_hash"] != hash1
    assert st_after["ready"] is False

    # Original file remains completely untouched
    assert compute_file_fingerprint(vid) == orig_fp
