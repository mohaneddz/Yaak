from __future__ import annotations

import numpy as np

from veil.export.renderer import apply_visual_ops_to_frame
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
    VisualOperation,
    VisualTarget,
)
from veil.policy.manifest import compile_edit_manifest, compose_canonical_visual_ops
from veil.processing.scene_intelligence import build_hierarchical_scene_events
from veil.processing.tracker import apply_asymmetric_mask_smoothing


def _dummy_media(duration_s: float = 60.0, cuts: list[float] | None = None) -> MediaItem:
    return MediaItem(
        id="m1",
        file_path="dummy.mp4",
        filename="dummy.mp4",
        fingerprint="fp1",
        file_size_bytes=1024,
        duration_s=duration_s,
        width=1280,
        height=720,
        fps=24.0,
        scene_boundaries=cuts or [],
        created_at="2026-12-21T00:00:00Z",
    )


def test_hierarchical_scene_intelligence_promotes_explicit_and_ignores_benign() -> None:
    # Sustained explicit nudity with a brief 2.5s dropout + corroborating non-verbal audio
    evs = [
        EventRecord(
            id="e1", media_id="m1", run_id="r1", category="nudity_explicit",
            raw_label="EXPLICIT", start_s=12.0, end_s=16.0, confidence=0.92,
            source_model="nudenet_320n", metadata={"evidence_frame_count": 8},
        ),
        EventRecord(
            id="e2", media_id="m1", run_id="r1", category="nudity_explicit",
            raw_label="EXPLICIT", start_s=18.5, end_s=24.0, confidence=0.88,
            source_model="nudenet_320n", metadata={"evidence_frame_count": 10},
        ),
        EventRecord(
            id="a1", media_id="m1", run_id="r2", category="inappropriate_audio",
            raw_label="MOAN", start_s=14.0, end_s=22.0, confidence=0.71,
            source_model="nonverbal_audio_ast",
        ),
        # Ordinary swimwear / revealing clothing in another shot must NOT promote to sexual_activity
        EventRecord(
            id="r1", media_id="m1", run_id="r1", category="revealing_clothing",
            raw_label="SWIMWEAR", start_s=35.0, end_s=50.0, confidence=0.85,
            source_model="nudenet_320n", metadata={"evidence_frame_count": 20},
        ),
    ]
    cuts = [10.0, 30.0]

    scene_evs = build_hierarchical_scene_events(
        events=evs, media_id="m1", run_id="r1", duration_s=60.0,
        scene_boundaries=cuts, conservative_scene_protection=False,
    )
    assert len(scene_evs) == 1
    assert scene_evs[0].category == "sexual_activity"
    assert scene_evs[0].start_s <= 12.0
    assert scene_evs[0].end_s >= 24.0
    assert scene_evs[0].end_s <= 30.0  # respects shot cut at 30.0s!

    # Conservative scene protection extends to enclosing shot boundaries [10.0, 30.0] (capped at +/-4s)
    cons_evs = build_hierarchical_scene_events(
        events=evs, media_id="m1", run_id="r1", duration_s=60.0,
        scene_boundaries=cuts, conservative_scene_protection=True,
    )
    assert len(cons_evs) == 1
    assert cons_evs[0].start_s == 10.0
    assert cons_evs[0].end_s >= 28.0


def test_asymmetric_mask_smoothing_expands_immediately_and_contracts_slowly() -> None:
    # Simulate erratic box pulsing: large -> tiny dropout -> large -> small
    raw = [
        TrackedBox(timestamp_s=0.0, x=200, y=150, w=220, h=300, confidence=0.9),
        TrackedBox(timestamp_s=0.1, x=240, y=180, w=60, h=70, confidence=0.4),   # sudden -93% drop!
        TrackedBox(timestamp_s=0.2, x=190, y=140, w=260, h=340, confidence=0.92),  # immediate growth!
        TrackedBox(timestamp_s=0.3, x=230, y=170, w=80, h=90, confidence=0.5),
        TrackedBox(timestamp_s=0.4, x=230, y=170, w=80, h=90, confidence=0.5),
    ]
    smooth = apply_asymmetric_mask_smoothing(
        raw, frame_width=1280, frame_height=720,
        neighbor_union_radius=1, shrink_rate_per_s=0.22, max_shrink_per_step=0.07,
    )
    assert len(smooth) == len(raw)

    # 1. Every original raw box must be 100% enclosed by its smoothed counterpart
    for r, s in zip(raw, smooth):
        assert s.x <= r.x and s.y <= r.y
        assert s.x + s.w >= r.x + r.w
        assert s.y + s.h >= r.y + r.h

    # 2. No erratic >15% single-step area shrink
    areas = [b.w * b.h for b in smooth]
    for i in range(1, len(areas)):
        if areas[i] < areas[i - 1]:
            shrink = (areas[i - 1] - areas[i]) / float(areas[i - 1])
            assert shrink <= 0.16, f"Unexpectedly steep shrink: {shrink:.3f}"


def test_canonical_mask_composition_and_renderer_dominance() -> None:
    ff_blackout = VisualOperation(
        event_id="ev_scene", category="sexual_activity",
        action=PolicyAction.COVER_FRAME, target=VisualTarget.ENTIRE_FRAME,
        method=VisualMethod.BLACKOUT, start_s=10.0, end_s=20.0,
    )
    reg_blur = VisualOperation(
        event_id="ev_reg", category="nudity_explicit",
        action=PolicyAction.BLUR_REGION, target=VisualTarget.SENSITIVE_REGIONS,
        method=VisualMethod.BLUR, start_s=11.0, end_s=19.0,
        regions=[TrackedBox(timestamp_s=11.0, x=100, y=100, w=120, h=120)],
    )
    ff_blur = VisualOperation(
        event_id="ev_ff_blur", category="revealing_clothing",
        action=PolicyAction.OBSCURE_FRAME, target=VisualTarget.ENTIRE_FRAME,
        method=VisualMethod.BLUR, start_s=10.0, end_s=20.0,
    )

    composed = compose_canonical_visual_ops([reg_blur, ff_blur, ff_blackout])
    # Only the dominant full-frame BLACKOUT survives!
    assert len(composed) == 1
    assert composed[0].event_id == "ev_scene"

    # Renderer dominance: even if passed unsorted [opaque_region, blur_region], blur cannot soften opaque cover
    frame = np.full((240, 320, 3), 200, dtype=np.uint8)
    opaque_op = VisualOperation(
        event_id="op_opaque", category="nudity_explicit",
        action=PolicyAction.COVER_REGION, target=VisualTarget.SENSITIVE_REGIONS,
        method=VisualMethod.BLACKOUT, start_s=0.0, end_s=5.0,
        regions=[TrackedBox(timestamp_s=1.0, x=60, y=60, w=100, h=100)],
    )
    blur_op = VisualOperation(
        event_id="op_blur", category="revealing_clothing",
        action=PolicyAction.BLUR_REGION, target=VisualTarget.SENSITIVE_REGIONS,
        method=VisualMethod.BLUR, start_s=0.0, end_s=5.0, blur_strength=35,
        regions=[TrackedBox(timestamp_s=1.0, x=40, y=40, w=140, h=140)],
    )
    out = apply_visual_ops_to_frame(frame.copy(), t=1.0, visual_ops=[opaque_op, blur_op])
    # Center of blackout box MUST remain pure black (0,0,0), never blurred grey!
    assert int(out[110, 110].max()) == 0


def test_manifest_preserves_audio_and_subtitles_while_deduplicating_visuals() -> None:
    media = _dummy_media(duration_s=30.0)
    evs = [
        EventRecord(
            id="ev_exp", media_id="m1", run_id="r1", category="nudity_explicit",
            raw_label="EXPLICIT", start_s=5.0, end_s=15.0, confidence=0.95,
            source_model="nudenet_320n", metadata={"evidence_frame_count": 12},
            tracked_regions=[TrackedBox(timestamp_s=5.0, x=100, y=100, w=200, h=200)],
        ),
        EventRecord(
            id="ev_aud", media_id="m1", run_id="r2", category="inappropriate_audio",
            raw_label="MOAN", start_s=6.0, end_s=14.0, confidence=0.75,
            source_model="nonverbal_audio_ast",
        ),
    ]
    policy = PolicyRecord(
        id="strict",
        name="Strict",
        updated_at="2026-12-21T00:00:00Z",
        conservative_scene_protection=True,
        rules={
            "sexual_activity": PolicyRule(
                category="sexual_activity",
                visual_target=VisualTarget.ENTIRE_FRAME,
                visual_method=VisualMethod.BLACKOUT,
                audio_action=AudioAction.MUTE,
            ),
            "nudity_explicit": PolicyRule(
                category="nudity_explicit",
                visual_target=VisualTarget.ENTIRE_PERSON,
                visual_method=VisualMethod.BLUR,
            ),
            "inappropriate_audio": PolicyRule(
                category="inappropriate_audio",
                visual_target=VisualTarget.NONE,
                visual_method=VisualMethod.NONE,
                audio_action=AudioAction.MUTE,
                subtitle_action=SubtitleAction.ORIGINAL,
            ),
        },
    )
    manifest = compile_edit_manifest(media, evs, policy)
    # Scene-level blackout subsumes the weaker region blur while keeping audio ops intact
    assert len(manifest.visual_ops) == 1
    assert manifest.visual_ops[0].category == "sexual_activity"
    assert manifest.visual_ops[0].method == VisualMethod.BLACKOUT
    assert len(manifest.audio_ops) >= 1
