from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from veil.db import Database, utc_now
from veil.detectors.base import RawFrameDetection
from veil.detectors.person_segmenter import PersonInstance, PersonSegmenterAdapter
from veil.export.renderer import apply_visual_ops_to_frame
from veil.main import create_app
from veil.models import (
    AudioAction,
    EventRecord,
    MediaItem,
    PolicyAction,
    PolicyRecord,
    PolicyRule,
    ReviewStatus,
    SubtitleAction,
    TrackedBox,
    VisualMethod,
    VisualTarget,
)
from veil.policy.manifest import compile_edit_manifest
from veil.processing.person_tracker import (
    build_persistent_person_tracks,
    synthesize_persistent_person_events,
)


def _dummy_media(path: str = "dummy.mp4") -> MediaItem:
    return MediaItem(
        id="m-v081",
        file_path=path,
        filename="dummy.mp4",
        fingerprint="fp-v081",
        file_size_bytes=1234,
        duration_s=10.0,
        width=640,
        height=360,
        fps=25.0,
        has_audio=True,
        audio_stream_count=1,
        created_at=utc_now(),
    )


def test_decoupled_policy_migration_and_multimodal_compilation() -> None:
    # 1. Legacy saved policy JSON (without visual_target/visual_method/audio_action/subtitle_action) migrates losslessly
    legacy_rule = PolicyRule(
        category="nudity_explicit",
        action=PolicyAction.COVER_PERSON,
        padding_s=0.3,
        blur_strength=40,
    )
    assert legacy_rule.enabled is True
    assert legacy_rule.visual_target == VisualTarget.ENTIRE_PERSON
    assert legacy_rule.visual_method == VisualMethod.OPAQUE_HIDE
    assert legacy_rule.audio_action == AudioAction.ORIGINAL
    assert legacy_rule.subtitle_action == SubtitleAction.ORIGINAL

    # 2. Decoupled rule combining entire_body + pixelate + bleep + redact simultaneously!
    combo_rule = PolicyRule(
        category="revealing_clothing",
        enabled=True,
        visual_target=VisualTarget.ENTIRE_BODY,
        visual_method=VisualMethod.PIXELATE,
        audio_action=AudioAction.BLEEP,
        subtitle_action=SubtitleAction.REDACT,
        padding_s=0.2,
        region_margin_pct=0.1,
        blur_strength=32,
    )
    media = _dummy_media()
    ev = EventRecord(
        id="ev-combo",
        media_id=media.id,
        run_id="r1",
        category="revealing_clothing",
        raw_label="FEMALE_BREAST_COVERED",
        start_s=2.0,
        end_s=5.0,
        confidence=0.88,
        source_model="nudenet_320n",
        tracked_regions=[TrackedBox(timestamp_s=3.0, x=220, y=120, w=60, h=60, confidence=0.88)],
        review_status=ReviewStatus.CONFIRMED,
        metadata={
            "body_regions": [{"timestamp_s": 3.0, "x": 180, "y": 60, "w": 140, "h": 260, "confidence": 0.92, "interpolated": False}],
            "person_regions": [{"timestamp_s": 3.0, "x": 180, "y": 30, "w": 140, "h": 290, "confidence": 0.92, "interpolated": False}],
        },
    )
    pol = PolicyRecord(id="p-combo", name="Combo", rules={"revealing_clothing": combo_rule}, updated_at=utc_now())
    man = compile_edit_manifest(media, [ev], pol)

    assert len(man.visual_ops) == 1
    assert man.visual_ops[0].target == VisualTarget.ENTIRE_BODY
    assert man.visual_ops[0].method == VisualMethod.PIXELATE
    assert man.visual_ops[0].regions[0].h == 260  # uses body_regions (not 290 full person or 60 anatomical)
    assert len(man.audio_ops) == 1
    assert man.audio_ops[0].action == PolicyAction.BLEEP_AUDIO
    assert len(man.subtitle_ops) == 1
    assert man.subtitle_ops[0].replacement_text == "███"

    # 3. Verify true mosaic pixelation changes high-frequency gradient ROI without turning it pure black
    rng = np.random.default_rng(7)
    frame = rng.integers(40, 220, size=(360, 640, 3), dtype=np.uint8)
    out = apply_visual_ops_to_frame(frame.copy(), 3.0, man.visual_ops)
    roi_orig = frame[80:280, 190:310]
    roi_pix = out[80:280, 190:310]
    assert not np.array_equal(roi_orig, roi_pix)
    assert float(roi_pix.mean()) > 40.0  # pixelated mosaic, NOT black fill
    # Distant untouched background pixel stays bit-exact
    assert np.array_equal(frame[10, 10], out[10, 10])


def test_persistent_person_tracker_bridges_detector_dropouts_without_touching_bystander() -> None:
    """
    Simulate 10 frames (0.0s..4.5s) with TWO people:
      - Person 1 (left, moving smoothly): NudeNet fires ONLY at t=0.0s and t=0.5s, then drops out for 4.0s!
      - Person 2 (right bystander): Never triggers NudeNet.
    PersistentPersonTracker must keep Person 1 censored for the entire 0.0s..4.5s while NEVER censoring Person 2.
    """
    frames = []
    timestamps = []
    fidxs = []
    person_schedule = []

    for i in range(10):
        t = round(i * 0.5, 3)
        fr = np.full((360, 640, 3), 30, dtype=np.uint8)
        # Person 1 wears bright pink/red torso, Person 2 wears blue jacket
        p1_x = 80 + i * 12
        fr[80:300, p1_x : p1_x + 90] = (140, 60, 230)
        fr[70:310, 460:550] = (220, 110, 40)
        frames.append(fr)
        timestamps.append(t)
        fidxs.append(i * 12)
        person_schedule.append([
            PersonInstance(person_id=1, box=(p1_x, 70, 95, 240), confidence=0.95),
            PersonInstance(person_id=2, box=(455, 65, 95, 250), confidence=0.95),
        ])

    anat_by_f = {
        0: [RawFrameDetection(frame_index=0, timestamp_s=0.0, category="revealing_clothing", raw_label="FEMALE_BREAST_COVERED", confidence=0.68, box=(100, 140, 50, 50))],
        12: [RawFrameDetection(frame_index=12, timestamp_s=0.5, category="revealing_clothing", raw_label="FEMALE_BREAST_COVERED", confidence=0.64, box=(112, 140, 50, 50))],
    }

    pseg = PersonSegmenterAdapter(backend="ssdlite")
    call_idx = {"k": 0}

    def _fake_detect(_fr):
        res = person_schedule[call_idx["k"]]
        call_idx["k"] += 1
        return res

    with patch.object(pseg, "detect_persons", side_effect=_fake_detect):
        tracks = build_persistent_person_tracks(
            frames_bgr=frames,
            timestamps_s=timestamps,
            frame_indices=fidxs,
            anatomical_by_fidx=anat_by_f,
            person_detector=pseg,
            frame_width=640,
            frame_height=360,
        )

    evs = synthesize_persistent_person_events(
        tracks, "m1", "r1", "nudenet_320n", duration_s=5.0, frame_width=640, frame_height=360, pad_s=0.2,
    )
    assert len(evs) == 1  # ONLY Person 1 censored, NEVER Bystander Person 2!
    ev = evs[0]
    assert ev.start_s == 0.0
    assert ev.end_s >= 4.5  # Censorship persisted across ALL 4.0s of NudeNet dropout!
    assert ev.metadata["observed_person_frames"] == 10
    assert ev.metadata["evidence_frame_count"] == 2
    assert ev.metadata["propagated_frame_count"] == 8
    assert all(b["x"] < 360 for b in ev.metadata["person_regions"])  # Bystander at x=455 untouched!


def test_library_delete_prune_clear_and_event_delete_api(tmp_path: Path) -> None:
    db = Database(tmp_path / "lib_ops.db")
    real_file = tmp_path / "exists.mp4"
    real_file.write_bytes(b"fake")

    m_ok = _dummy_media(str(real_file)).model_copy(update={"id": "m-ok"})
    m_missing = _dummy_media(str(tmp_path / "gone.mp4")).model_copy(update={"id": "m-missing"})
    db.upsert_media(m_ok)
    db.upsert_media(m_missing)

    client = TestClient(create_app(db=db))

    # Prune missing removes only m-missing
    r_prune = client.post("/api/media/prune-missing")
    assert r_prune.status_code == 200
    assert r_prune.json()["pruned_ids"] == ["m-missing"]
    assert [m["id"] for m in client.get("/api/media").json()] == ["m-ok"]

    # Missing preview returns 404 (not 500)
    db.upsert_media(m_missing)
    assert client.get("/api/media/m-missing/preview?t=0.5&safe=true").status_code == 404

    # Batch delete & Clear all
    assert client.post("/api/media/batch-delete", json={"media_ids": ["m-missing"]}).json()["deleted_count"] == 1
    assert client.post("/api/media/clear-all").json()["deleted_count"] == 1
    assert client.get("/api/media").json() == []
