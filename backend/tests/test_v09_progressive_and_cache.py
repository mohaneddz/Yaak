from __future__ import annotations

import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from tests.fixtures_gen import generate_synthetic_fixture
from veil.db import Database, utc_now
from veil.jobs import JobRegistry
from veil.main import create_app
from veil.media.probe import probe_media
from veil.models import (
    AnalysisMode,
    AnalysisRequest,
    MediaItem,
    ReviewStatus,
)
from veil.processing.progressive import ProgressiveLookaheadManager, screen_frame_at_pts
from veil.processing.runner import run_analysis


def _make_item(path: Path, mid: str = "m-v09") -> MediaItem:
    p = probe_media(path)
    return MediaItem(
        id=mid,
        file_path=p.file_path,
        filename=p.filename,
        fingerprint=p.fingerprint,
        file_size_bytes=p.file_size_bytes,
        duration_s=p.duration_s,
        width=p.width,
        height=p.height,
        fps=p.fps,
        video_codec=p.video_codec,
        audio_codec=p.audio_codec,
        has_audio=p.has_audio,
        audio_stream_count=p.audio_stream_count,
        audio_sample_rate=p.audio_sample_rate,
        audio_channels=p.audio_channels,
        browser_compatible=p.browser_compatible,
        embedded_subtitle_count=len(p.embedded_subtitles),
        subtitle_path=None,
        scene_boundaries=[],
        created_at=utc_now(),
    )


def test_profile_lifecycle_validation_and_preset_protection(tmp_path: Path) -> None:
    db = Database(tmp_path / "profiles.db")
    client = TestClient(create_app(db=db))

    # Empty & duplicate name validation
    assert client.post("/api/policies", json={"name": "   "}).status_code == 400
    assert client.post("/api/policies", json={"name": "Balanced"}).status_code == 409

    # Create custom profile
    r_new = client.post("/api/policies", json={"name": "Family Night", "clone_from_id": "strict"})
    assert r_new.status_code == 200
    pid = r_new.json()["id"]
    assert r_new.json()["is_builtin"] is False

    # Rename custom profile
    r_ren = client.patch(f"/api/policies/{pid}", json={"name": "Family Strict"})
    assert r_ren.status_code == 200
    assert r_ren.json()["name"] == "Family Strict"

    # Built-in presets cannot be renamed or deleted, but CAN be duplicated & reset
    assert client.patch("/api/policies/default", json={"name": "Hacked"}).status_code == 400
    assert client.delete("/api/policies/strict").status_code == 400
    r_dup = client.post("/api/policies/strict/duplicate", json={"name": ""})
    assert r_dup.status_code == 200
    assert r_dup.json()["is_builtin"] is False
    r_rst = client.post("/api/policies/strict/reset")
    assert r_rst.status_code == 200
    assert r_rst.json()["name"] == "Strict (Whole-Person)"

    # Delete custom profiles cleanly
    assert client.delete(f"/api/policies/{pid}").status_code == 200
    assert client.delete(f"/api/policies/{r_dup.json()['id']}").status_code == 200


def test_app_settings_and_cache_bypass_preserving_manual_edits(tmp_path: Path) -> None:
    vid, _srt = generate_synthetic_fixture(tmp_path / "synth_cache")
    db = Database(tmp_path / "cache.db")
    item = _make_item(vid)
    db.upsert_media(item)
    client = TestClient(create_app(db=db))

    # Persist app settings
    r_set = client.put(
        "/api/settings/app",
        json={"use_cached_analysis": False, "viewing_protection_mode": "protected_playback", "lookahead_window_s": 30},
    )
    assert r_set.status_code == 200
    got = client.get("/api/settings/app").json()
    assert got["use_cached_analysis"] is False
    assert got["viewing_protection_mode"] == "protected_playback"
    assert got["lookahead_window_s"] == 30.0

    # First run (fresh)
    runs1, evs1 = run_analysis(
        db, item, AnalysisRequest(detector_ids=["synthetic_marker"], analysis_mode=AnalysisMode.FAST, use_cache=True)
    )
    assert len(runs1) == 1 and runs1[0].cached is False
    assert len(evs1) >= 1

    # Second run with use_cache=True -> cache hit!
    runs2, _ = run_analysis(
        db, item, AnalysisRequest(detector_ids=["synthetic_marker"], analysis_mode=AnalysisMode.FAST, use_cache=True)
    )
    assert len(runs2) == 1 and runs2[0].cached is True

    # Manually confirm/edit first event -> marked manual_edited=True
    edited = db.update_event(evs1[0].id, review_status=ReviewStatus.CONFIRMED)
    assert edited is not None and edited.metadata.get("manual_edited") is True

    # Third run with use_cache=False -> fresh run, does NOT reuse cache, AND preserves manual edit!
    runs3, evs3 = run_analysis(
        db, item, AnalysisRequest(detector_ids=["synthetic_marker"], analysis_mode=AnalysisMode.FAST, use_cache=False)
    )
    assert len(runs3) == 1 and runs3[0].cached is False
    assert any(e.id == edited.id and e.review_status == ReviewStatus.CONFIRMED for e in evs3)

    # Clear analysis cache preserves manual edits by default
    r_clr = client.delete("/api/system/analysis-cache?preserve_manual=true")
    assert r_clr.status_code == 200
    remaining = db.list_events(item.id)
    assert any(e.id == edited.id for e in remaining)


def test_instrumented_job_progress_never_fabricates_early_eta() -> None:
    reg = JobRegistry()
    st = reg.start_job("analysis", stage="Preparing media", total_duration_s=120.0, indeterminate=True)
    snap0 = reg.get_job(st.job_id)
    assert snap0 is not None
    assert snap0["indeterminate"] is True
    assert snap0["eta_s"] is None  # Never fabricated during indeterminate phase!

    reg.update_progress(st.job_id, stage="Visual screening", processed_frames=10, total_frames_est=240, analyzed_duration_s=5.0)
    snap1 = reg.get_job(st.job_id)
    assert snap1 is not None
    assert snap1["indeterminate"] is False
    assert snap1["eta_s"] is None  # Still < 1.5s elapsed -> not fabricated!


def test_pts_frame_screening_and_progressive_lookahead(tmp_path: Path) -> None:
    vid, _srt = generate_synthetic_fixture(tmp_path / "synth_prog")
    db = Database(tmp_path / "prog.db")
    item = _make_item(vid)
    db.upsert_media(item)
    pol = db.get_policy("default")
    assert pol is not None

    # Exact PTS single-frame screening: cold + warm cache hit
    r1 = screen_frame_at_pts(item, timestamp_s=1.0, policy=pol)
    assert r1["cached"] is False
    assert "scope_note" in r1
    r2 = screen_frame_at_pts(item, timestamp_s=1.0, policy=pol)
    assert r2["cached"] is True

    # Progressive lookahead scheduling & coverage persistence
    mgr = ProgressiveLookaheadManager()
    res = mgr.schedule_lookahead(db, item, position_s=0.0, window_s=15.0, continue_background=False, wait_first_chunk=True)
    assert res["safe_to_play"] is True
    assert res["coverage"]["analyzed_ratio"] > 0.5
    st = mgr.get_status(db, item, position_s=1.0, buffer_s=3.0)
    assert st["safe_to_play"] is True
