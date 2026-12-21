from __future__ import annotations

import numpy as np

from veil.db import DEFAULT_POLICY_RULES, utc_now
from veil.detectors.base import RawFrameDetection
from veil.detectors.nonverbal_audio import AudioWindowScore, NonVerbalAudioAdapter
from veil.detectors.semantic_temporal import FrameSemanticScore, apply_temporal_hysteresis
from veil.export.renderer import apply_visual_ops_to_frame
from veil.models import (
    AnalysisMode,
    AnalysisRequest,
    EventRecord,
    MediaItem,
    PolicyAction,
    PolicyRecord,
    PolicyRule,
    ReviewStatus,
    TrackedBox,
)
from veil.policy.manifest import compile_edit_manifest
from veil.processing.merger import merge_visual_detections
from veil.processing.runner import resolve_analysis_mode


def test_bidirectional_bytetrack_kalman_occlusion_lowconf_and_shot_cut():
    """Verify persistent tracking bridges low-conf dips & 0.5s occlusions while stopping at shot cuts."""
    dets: list[RawFrameDetection] = []
    # Continuous moving object from t=0.4s..4.0s at 5 fps with low-conf dip at 1.2..1.8s & occlusion at 2.4..2.9s
    for i in range(2, 21):
        t = round(i * 0.2, 3)
        if 2.4 <= t <= 2.9:
            continue  # occlusion dropout
        conf = 0.20 if 1.2 <= t <= 1.8 else 0.80
        x = int(60 + i * 12)
        y = 100
        dets.append(
            RawFrameDetection(
                timestamp_s=t,
                frame_index=i,
                category="nudity_explicit",
                raw_label="EXPOSED",
                confidence=conf,
                box=(x, y, 70, 90),
            )
        )
    # Short 120ms flash in shot 2 (after shot cut at 4.5s) — must NOT be discarded!
    dets.append(
        RawFrameDetection(
            timestamp_s=6.0,
            frame_index=30,
            category="nudity_explicit",
            raw_label="EXPOSED",
            confidence=0.85,
            box=(240, 120, 60, 60),
        )
    )

    events = merge_visual_detections(
        detections=dets,
        media_id="m1",
        run_id="r1",
        source_model="test",
        duration_s=8.0,
        frame_width=640,
        frame_height=360,
        sample_fps=5.0,
        min_confidence=0.35,
        max_gap_s=1.2,
        pad_s=0.1,
        scene_boundaries=[4.5],
    )
    # Shot 1 must stay unified as 1 continuous track; Shot 2 short flash preserved as track 2
    assert len(events) == 2
    assert events[0].end_s <= 4.5  # strict shot-cut termination
    assert events[0].metadata["low_conf_recovered"] >= 3
    assert events[1].start_s >= 4.5


def test_whole_person_policy_compilation_and_rendering():
    """Verify blur_person and cover_person use full person geometry & conservative fallback."""
    media = MediaItem(
        id="m_person",
        file_path="dummy.mp4",
        filename="dummy.mp4",
        fingerprint="fp1",
        file_size_bytes=100,
        duration_s=5.0,
        width=640,
        height=360,
        fps=25.0,
        has_audio=False,
        created_at=utc_now(),
    )
    ev = EventRecord(
        id="ev1",
        media_id="m_person",
        run_id="r1",
        category="nudity_explicit",
        raw_label="EXPOSED",
        start_s=1.0,
        end_s=3.0,
        confidence=0.9,
        source_model="nudenet_320n",
        tracked_regions=[TrackedBox(timestamp_s=2.0, x=200, y=150, w=50, h=50, confidence=0.9)],
        review_status=ReviewStatus.CONFIRMED,
        metadata={
            "person_regions": [
                {"timestamp_s": 2.0, "x": 160, "y": 40, "w": 130, "h": 280, "confidence": 0.95, "interpolated": False}
            ]
        },
    )
    rules = dict(DEFAULT_POLICY_RULES)
    rules["nudity_explicit"] = PolicyRule(
        category="nudity_explicit",
        action=PolicyAction.COVER_PERSON,
        uncertain_action=PolicyAction.COVER_PERSON,
        min_confidence=0.35,
        padding_s=0.0,
        region_margin_pct=0.0,
        region_margin_px=0,
    )
    pol = PolicyRecord(id="p1", name="Whole Person", rules=rules, updated_at=utc_now())
    man = compile_edit_manifest(media, [ev], pol)
    assert len(man.visual_ops) == 1
    assert man.visual_ops[0].action == PolicyAction.COVER_PERSON
    assert man.visual_ops[0].regions[0].h == 280

    # Render onto synthetic frame: person covered, distant bystander untouched
    frame = np.full((360, 640, 3), 200, dtype=np.uint8)
    out = apply_visual_ops_to_frame(frame, 2.0, man.visual_ops)
    assert int(out[80, 200].mean()) == 0       # covered whole person head/torso
    assert int(out[80, 550].mean()) == 200     # innocent bystander untouched


def test_shot_aware_temporal_hysteresis_and_nonverbal_audio_fusion():
    """Verify temporal hysteresis bridges brief dips inside a shot and AST audio-visual fusion works."""
    scores = [
        FrameSemanticScore(timestamp_s=0.5, frame_index=1, margins={"kissing": 0.05}, probs={"kissing": 0.6}, top_negative="neg_ordinary"),
        FrameSemanticScore(timestamp_s=1.0, frame_index=2, margins={"kissing": 0.022}, probs={"kissing": 0.28}, top_negative="neg_ordinary"),  # brief dip kept by hysteresis!
        FrameSemanticScore(timestamp_s=1.5, frame_index=3, margins={"kissing": 0.06}, probs={"kissing": 0.65}, top_negative="neg_ordinary"),
        # After hard shot cut at 2.0s, low score must NOT bleed across cut
        FrameSemanticScore(timestamp_s=2.5, frame_index=5, margins={"kissing": 0.022}, probs={"kissing": 0.25}, top_negative="neg_ordinary"),
    ]
    dets = apply_temporal_hysteresis(scores, scene_boundaries=[2.0], enter_margin=0.036, stay_margin=0.018, smooth_radius=0)
    assert [d.timestamp_s for d in dets] == [0.5, 1.0, 1.5]

    nv = NonVerbalAudioAdapter(score_threshold=0.28)
    win_scores = [
        AudioWindowScore(start_s=1.0, end_s=3.0, target_prob=0.38, target_label="Groan", confusable_prob=0.22, confusable_label="Speech", net_score=0.237, rms=0.05),
    ]
    # Audio-only below threshold (0.237 < 0.28)
    assert len(nv.aggregate_events(win_scores, "m1", "r1", visual_events=[])) == 0
    # With overlapping visual suggestive/kissing context -> boosted (+0.12 -> 0.357 >= 0.28)
    vis_ev = EventRecord(id="v1", media_id="m1", run_id="r1", category="kissing", raw_label="KISS", start_s=0.8, end_s=3.2, confidence=0.8, source_model="clip")
    fused = nv.aggregate_events(win_scores, "m1", "r1", visual_events=[vis_ev])
    assert len(fused) == 1 and fused[0].metadata["audio_visual_supported"] is True

    # Every-frame mode resolves to native media fps
    cfg = resolve_analysis_mode(AnalysisRequest(analysis_mode=AnalysisMode.EVERY_FRAME), media_fps=23.976)
    assert abs(cfg.sample_fps - 23.976) < 1e-3 and not cfg.skip_frame_noref
