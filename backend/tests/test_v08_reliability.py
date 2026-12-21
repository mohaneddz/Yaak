from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from tests.fixtures_gen import generate_synthetic_fixture
from veil.db import Database, utc_now
from veil.detectors.base import RawFrameDetection
from veil.detectors.person_segmenter import PersonInstance, PersonSegmenterAdapter
from veil.media.probe import probe_media
from veil.models import (
    AnalysisMode,
    AnalysisRequest,
    EventRecord,
    MediaItem,
    PolicyAction,
    ReviewStatus,
)
from veil.policy.manifest import compile_edit_manifest
from veil.processing.fusion import fuse_multimodal_events
from veil.processing.merger import merge_visual_detections
from veil.processing.runner import (
    resolve_analysis_mode,
    run_shared_visual_and_parallel_audio,
)
from veil.processing.tracker import (
    build_bytetrack_kalman_tracks,
    interpolate_tracked_boxes,
    smooth_and_interpolate_track,
)


def _make_media_item(path: Path, subtitle_path: Path | None = None) -> MediaItem:
    p = probe_media(path)
    return MediaItem(
        id="media-v08",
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
        subtitle_path=str(subtitle_path) if subtitle_path else None,
        scene_boundaries=[],
        created_at=utc_now(),
    )


def test_four_builtin_profiles_seeded(tmp_path: Path) -> None:
    db = Database(tmp_path / "veil_v08.db")
    policies = {p.id: p for p in db.list_policies()}

    assert {"default", "strict", "maximum", "custom"}.issubset(policies.keys())
    assert policies["default"].name == "Balanced"
    assert policies["strict"].rules["nudity_explicit"].action == PolicyAction.COVER_PERSON
    assert policies["strict"].rules["nudity_partial"].action == PolicyAction.BLUR_PERSON
    assert policies["maximum"].rules["nudity_explicit"].action == PolicyAction.SKIP_INTERVAL
    assert policies["maximum"].rules["kissing"].action == PolicyAction.SKIP_INTERVAL
    assert policies["maximum"].rules["suggestive_scene"].action == PolicyAction.COVER_FRAME


def test_adaptive_analysis_mode_schedule() -> None:
    req = AnalysisRequest(detector_ids=["nudenet_320n"], analysis_mode=AnalysisMode.ADAPTIVE)
    sched = resolve_analysis_mode(req, media_fps=30.0)
    assert sched.mode == AnalysisMode.ADAPTIVE
    assert sched.sample_fps == 2.0
    assert sched.adaptive_refine is True
    assert sched.refine_fps >= 8.0


def test_person_segmenter_unification_and_closeup_fallback() -> None:
    adapter = PersonSegmenterAdapter(backend="ssdlite")
    frame = np.zeros((360, 640, 3), dtype=np.uint8)

    # Case 1: Two anatomical boxes inside ONE person get unified into one shared person_box
    dets_multi = [
        RawFrameDetection(
            frame_index=0, timestamp_s=1.0, category="nudity_explicit",
            raw_label="A", confidence=0.85, box=(120, 60, 40, 40), metadata={},
        ),
        RawFrameDetection(
            frame_index=0, timestamp_s=1.0, category="nudity_explicit",
            raw_label="B", confidence=0.80, box=(125, 130, 45, 45), metadata={},
        ),
    ]
    fake_persons = [PersonInstance(person_id=1, box=(100, 30, 90, 260), confidence=0.92)]
    with patch.object(adapter, "detect_persons", return_value=fake_persons):
        out = adapter.elevate_detections_to_persons(frame, dets_multi, frame_width=640, frame_height=360)

    assert all(d.metadata["person_localized"] is True for d in out)
    assert all(d.metadata["localization_reliable"] is True for d in out)
    assert out[0].metadata["person_id"] == out[1].metadata["person_id"] == 1
    assert out[0].metadata["person_box"] == out[1].metadata["person_box"]

    # Case 2: Large close-up anatomical box (>= 28% frame area) with NO person match escalates conservatively to full frame
    det_closeup = [
        RawFrameDetection(
            frame_index=1, timestamp_s=2.0, category="nudity_explicit",
            raw_label="CLOSEUP", confidence=0.9, box=(80, 30, 400, 220), metadata={},
        )
    ]
    with patch.object(adapter, "detect_persons", return_value=[]):
        out_cu = adapter.elevate_detections_to_persons(frame, det_closeup, frame_width=640, frame_height=360)

    assert out_cu[0].metadata["person_localized"] is False
    assert out_cu[0].metadata["localization_reliable"] is False
    assert out_cu[0].metadata["closeup_fallback"] is True
    assert out_cu[0].metadata["person_box"] == [0, 0, 640, 360]


def test_tracker_pre_onset_projection_and_person_regions_propagation() -> None:
    # Fast-moving subject moving +60 px/s horizontally; detected at t=2.0, 2.5, 3.0
    dets = [
        RawFrameDetection(
            frame_index=60, timestamp_s=2.0, category="nudity_explicit",
            raw_label="X", confidence=0.88, box=(200, 100, 50, 50),
            metadata={"person_localized": True, "person_box": [170, 50, 110, 220]},
        ),
        RawFrameDetection(
            frame_index=75, timestamp_s=2.5, category="nudity_explicit",
            raw_label="X", confidence=0.86, box=(230, 100, 50, 50),
            metadata={"person_localized": True, "person_box": [200, 50, 110, 220]},
        ),
        RawFrameDetection(
            frame_index=90, timestamp_s=3.0, category="nudity_explicit",
            raw_label="X", confidence=0.90, box=(260, 100, 50, 50),
            metadata={"person_localized": True, "person_box": [230, 50, 110, 220]},
        ),
    ]
    tracks = build_bytetrack_kalman_tracks(dets, max_gap_s=1.0)
    assert len(tracks) == 1
    smoothed = smooth_and_interpolate_track(
        tracks[0],
        step_s=0.1,
        pad_start_s=1.7,
        frame_width=640,
        frame_height=360,
    )
    # Pre-onset backward velocity projection should place the padded box at x < 200
    assert smoothed[0].timestamp_s == 1.7
    assert smoothed[0].x < 200

    evs = merge_visual_detections(
        media_id="m1",
        run_id="r1",
        source_model="nudenet_320n",
        detections=dets,
        duration_s=5.0,
        frame_width=640,
        frame_height=360,
    )
    assert len(evs) == 1
    ev = evs[0]
    assert ev.metadata.get("person_regions"), "Parallel RTS whole-person regions must be propagated!"
    assert ev.metadata.get("person_localized_ratio") == 1.0
    assert len(ev.metadata["person_regions"]) >= 3


def test_multimodal_fusion_corroboration_preservation_and_profanity_reconcile() -> None:
    events = [
        # Overlapping visual intimacy + uncertain non-verbal audio -> corroborated!
        EventRecord(
            id="e_vis", media_id="m", run_id="r1", category="kissing", raw_label="kissing",
            start_s=10.0, end_s=14.0, confidence=0.72, source_model="semantic_temporal_mobileclip2",
            metadata={},
        ),
        EventRecord(
            id="e_nv", media_id="m", run_id="r2", category="inappropriate_audio", raw_label="panting",
            start_s=11.0, end_s=13.5, confidence=0.60, source_model="nonverbal_audio_ast",
            uncertain=True, uncertainty_reason="borderline", metadata={},
        ),
        # Standalone audio-only event with NO visual evidence -> MUST be preserved!
        EventRecord(
            id="e_nv_solo", media_id="m", run_id="r2", category="inappropriate_audio", raw_label="groan",
            start_s=30.0, end_s=32.0, confidence=0.82, source_model="nonverbal_audio_ast",
            metadata={},
        ),
        # Duplicate profanity from subtitle + whisper -> reconciled into 1 union event!
        EventRecord(
            id="e_p_sub", media_id="m", run_id="r3", category="profanity", raw_label="damn",
            start_s=40.0, end_s=40.6, confidence=0.95, source_model="subtitle_profanity",
            metadata={},
        ),
        EventRecord(
            id="e_p_asr", media_id="m", run_id="r4", category="profanity", raw_label="damn",
            start_s=39.9, end_s=40.75, confidence=0.88, source_model="whisper_profanity",
            metadata={},
        ),
    ]

    fused = fuse_multimodal_events(events, scene_boundaries=[20.0, 35.0])
    assert len(fused) == 4  # 2 profanity reconciled into 1, all others preserved

    by_id = {e.id: e for e in fused}
    assert by_id["e_nv"].metadata.get("multimodal_corroborated") is True
    assert by_id["e_nv"].confidence > 0.60
    assert by_id["e_nv"].uncertain is False  # boosted above 0.65 -> resolved!
    assert by_id["e_vis"].metadata.get("audio_corroborated") is True
    assert by_id["e_vis"].metadata["scene_id"] == 0
    assert "e_nv_solo" in by_id  # strong single-modality never dropped!
    assert by_id["e_nv_solo"].metadata["scene_id"] == 1

    prof = [e for e in fused if e.category == "profanity"]
    assert len(prof) == 1
    assert prof[0].start_s == 39.9
    assert prof[0].end_s == 40.75
    assert set(prof[0].metadata["fused_sources"]) == {"subtitle_profanity", "whisper_profanity"}
    assert prof[0].metadata["scene_id"] == 2


def test_shared_visual_and_parallel_audio_runner_end_to_end(tmp_path: Path) -> None:
    vid, srt = generate_synthetic_fixture(tmp_path / "synth_v08")
    orig_sha = hashlib.sha256(vid.read_bytes()).hexdigest()

    db = Database(tmp_path / "shared_runner.db")
    item = _make_media_item(vid, subtitle_path=srt)
    db.upsert_media(item)

    timings: dict = {}
    runs, fused = run_shared_visual_and_parallel_audio(
        db,
        item,
        AnalysisRequest(
            detector_ids=["synthetic_marker", "subtitle_profanity"],
            analysis_mode=AnalysisMode.THOROUGH,
            force_rerun=True,
        ),
        stage_timings=timings,
    )

    assert len(runs) == 2
    assert timings.get("total_wall_s", 0.0) > 0.0
    assert any(e.category == "test_marker" for e in fused)
    assert any(e.category == "profanity" for e in fused)
    assert all("scene_id" in e.metadata for e in fused)

    # Strict manifest compiles cleanly from fused events
    strict_pol = db.get_policy("strict")
    assert strict_pol is not None
    manifest = compile_edit_manifest(item, fused, strict_pol, runs=runs)
    assert len(manifest.audio_ops) >= 1

    # Source file completely untouched
    assert hashlib.sha256(vid.read_bytes()).hexdigest() == orig_sha
