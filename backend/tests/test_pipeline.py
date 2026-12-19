from __future__ import annotations

import subprocess
from pathlib import Path
import cv2
import numpy as np
import pysubs2
import pytest
from fastapi.testclient import TestClient

from tests.fixtures_gen import generate_synthetic_fixture
from veil.db import Database
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.export.renderer import render_filtered_export
from veil.main import create_app
from veil.media.probe import compute_file_fingerprint
from veil.models import PolicyAction, PolicyRecord, PolicyRule
from veil.policy.manifest import compile_edit_manifest


@pytest.fixture(scope="module")
def synthetic_media(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("veil_fixtures")
    return generate_synthetic_fixture(tmp_dir)


def _measure_audio_rms(video_path: Path, start_s: float, duration_s: float) -> float:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{duration_s:.3f}",
        "-i",
        str(video_path),
        "-f",
        "s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples ** 2)))


def test_nudenet_adapter_loads_and_runs_cleanly_on_synthetic_frame():
    """
    Verify real NudeNet 3.4.2 (320n.onnx) adapter metadata, provider fallback,
    and inference on a non-explicit synthetic frame (zero false positives).
    NOTE: This is an adapter smoke test, NOT labeled explicit-content validation.
    """
    adapter = NudeNetAdapter()
    info = adapter.info()
    assert info.id == "nudenet_320n"
    assert "MIT" in info.license
    assert len(info.raw_classes) == 18
    assert len(info.providers) >= 1

    frame = np.full((360, 640, 3), (40, 50, 60), dtype=np.uint8)
    cv2.rectangle(frame, (100, 100), (260, 240), (180, 120, 80), -1)
    dets = adapter.detect_frame(frame, timestamp_s=0.0, frame_index=0, min_confidence=0.35)
    assert isinstance(dets, list)
    assert all(d.category != "nudity_explicit" for d in dets)


def test_full_end_to_end_pipeline_with_synthetic_fixture(synthetic_media, tmp_path):
    video_path, srt_path = synthetic_media
    orig_fingerprint = compute_file_fingerprint(video_path)

    db = Database(db_path=tmp_path / "test_veil.db")
    app = create_app(db=db)
    client = TestClient(app)

    # 1. Health & detectors
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["local_only"] is True

    # 2. Ingest local video + subtitle
    resp = client.post(
        "/api/media/ingest",
        json={"file_path": str(video_path), "subtitle_path": str(srt_path), "detect_scenes": True},
    )
    assert resp.status_code == 200, resp.text
    media = resp.json()
    assert media["width"] == 640
    assert media["height"] == 360
    assert media["has_audio"] is True
    assert 11.8 <= media["duration_s"] <= 12.2
    # Should detect scene cuts near 4.0s and 8.0s
    assert len(media["scene_boundaries"]) >= 2

    media_id = media["id"]

    # 3. Run synthetic visual detector + subtitle profanity detector
    an_resp = client.post(
        f"/api/media/{media_id}/analyze",
        json={
            "detector_ids": ["synthetic_marker", "subtitle_profanity"],
            "sample_fps": 4.0,
            "min_confidence": 0.5,
            "max_gap_s": 0.8,
            "pad_s": 0.05,
            "respect_scene_boundaries": True,
            "force_rerun": False,
        },
    )
    assert an_resp.status_code == 200, an_resp.text
    an_data = an_resp.json()
    assert len(an_data["runs"]) == 2
    assert all(not r["cached"] for r in an_data["runs"])

    events = an_data["events"]
    marker_events = [e for e in events if e["category"] == "test_marker"]
    profanity_events = [e for e in events if e["category"] == "profanity"]

    # Two distinct marker intervals (1-3s and 5-7s) separated by scene cut at 4.0s
    assert len(marker_events) == 2
    assert len(marker_events[0]["tracked_regions"]) >= 5  # interpolated moving boxes
    assert len(profanity_events) == 1
    assert "fudgecracker" in profanity_events[0]["metadata"]["matched_terms"]

    # 4. Verify cache hit on identical re-run
    cached_resp = client.post(
        f"/api/media/{media_id}/analyze",
        json={
            "detector_ids": ["synthetic_marker", "subtitle_profanity"],
            "sample_fps": 4.0,
            "min_confidence": 0.5,
            "max_gap_s": 0.8,
            "pad_s": 0.05,
            "respect_scene_boundaries": True,
            "force_rerun": False,
        },
    )
    assert cached_resp.status_code == 200
    assert all(r["cached"] for r in cached_resp.json()["runs"])

    # 5. Verify safe-by-default preview vs unblurred preview
    safe_jpg = client.get(f"/api/media/{media_id}/preview?t=2.0&safe=true").content
    raw_jpg = client.get(f"/api/media/{media_id}/preview?t=2.0&safe=false").content
    safe_img = cv2.imdecode(np.frombuffer(safe_jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
    raw_img = cv2.imdecode(np.frombuffer(raw_jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
    safe_sharpness = float(cv2.Laplacian(safe_img, cv2.CV_64F).var())
    raw_sharpness = float(cv2.Laplacian(raw_img, cv2.CV_64F).var())
    assert safe_sharpness < raw_sharpness * 0.25

    # 6. Configure mixed policy:
    #    - First marker event (1-3s): keep as test_marker -> BLUR_REGION
    #    - Second marker event (5-7s): re-categorize to "skip_zone" -> SKIP_INTERVAL
    #    - Profanity event (3-4.5s): MUTE_AUDIO (plus test subtitle replacement separately)
    second_marker_id = marker_events[1]["id"]
    patch_resp = client.patch(
        f"/api/events/{second_marker_id}",
        json={"category": "skip_zone", "review_status": "confirmed"},
    )
    assert patch_resp.status_code == 200

    policy = PolicyRecord(
        id="test_combined",
        name="Combined Visual+Audio+Skip Policy",
        rules={
            "test_marker": PolicyRule(
                category="test_marker",
                action=PolicyAction.BLUR_REGION,
                min_confidence=0.5,
                padding_s=0.0,
                blur_strength=24,
            ),
            "skip_zone": PolicyRule(
                category="skip_zone",
                action=PolicyAction.SKIP_INTERVAL,
                min_confidence=0.5,
                padding_s=0.0,
            ),
            "profanity": PolicyRule(
                category="profanity",
                action=PolicyAction.MUTE_AUDIO,
                min_confidence=0.5,
                padding_s=0.0,
            ),
        },
        updated_at="2026-01-01T00:00:00Z",
    )
    db.save_policy(policy)

    media_item = db.get_media(media_id)
    assert media_item is not None
    all_events = db.list_events(media_id)
    manifest = compile_edit_manifest(media_item, all_events, policy)

    assert len(manifest.visual_ops) == 1
    assert len(manifest.audio_ops) == 1
    assert len(manifest.skip_intervals) == 1
    assert len(manifest.keep_segments) == 2

    # 7. Render filtered export
    export_res = render_filtered_export(
        media=media_item,
        manifest=manifest,
        output_dir=tmp_path / "exports",
    )
    out_video = Path(export_res.output_video_path)
    out_subs = Path(export_res.output_subtitle_path)
    assert out_video.exists()
    assert out_subs.exists()

    # Verify duration matches expected post-skip duration (~10s instead of 12s)
    assert abs(export_res.actual_video_duration_s - export_res.expected_duration_s) < 0.15
    # Verify A/V sync drift is small (< 80 ms)
    assert export_res.av_sync_drift_ms is not None
    assert export_res.av_sync_drift_ms < 80.0

    # Verify audio muting worked during 3.2s..4.2s vs audible tone at 0.5s..1.5s
    audible_rms = _measure_audio_rms(out_video, start_s=0.5, duration_s=1.0)
    muted_rms = _measure_audio_rms(out_video, start_s=3.2, duration_s=1.0)
    assert audible_rms > 0.05
    assert muted_rms < 0.01

    # Verify subtitle timestamp remapping after skip (~2.1s skipped at ~5.0s..7.1s)
    remapped_subs = pysubs2.load(str(out_subs), encoding="utf-8")
    texts = [line.text for line in remapped_subs]
    assert not any("second scene marker" in t for t in texts)
    cue4 = next(line for line in remapped_subs if "After the cut" in line.text)
    skipped_dur = manifest.skip_intervals[0].end_s - manifest.skip_intervals[0].start_s
    expected_cue4_start = 8.5 - skipped_dur
    assert abs((cue4.start / 1000.0) - expected_cue4_start) < 0.05

    # Verify original source file was never modified
    assert compute_file_fingerprint(video_path) == orig_fingerprint
