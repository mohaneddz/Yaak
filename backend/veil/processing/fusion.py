from __future__ import annotations

from typing import Any
from veil.models import EventRecord, ReviewStatus
from veil.processing.scene_intelligence import build_hierarchical_scene_events


def fuse_multimodal_events(
    events: list[EventRecord],
    scene_boundaries: list[float] | None = None,
    duration_s: float | None = None,
    conservative_scene_protection: bool = False,
) -> list[EventRecord]:
    """
    Canonical multimodal evidence fusion combining anatomical detections, person tracks,
    semantic temporal intervals, non-verbal audio events, profanity, and subtitles.

    Principles:
    - Strong single-modality evidence is NEVER silently rejected because another modality is silent.
    - Overlapping audio + visual intimate/explicit signals corroborate each other and raise calibrated confidence.
    - Overlapping profanity detections from subtitles and speech are reconciled cleanly without duplicate intervals.
    - Independent categories remain configurable by the downstream policy engine.
    """
    if not events:
        return []

    vis_intimate = [
        e for e in events
        if e.category in ("nudity_explicit", "sexual_activity", "suggestive_scene", "kissing")
        and e.review_status != ReviewStatus.REJECTED
    ]
    audio_nv = [
        e for e in events
        if e.category == "inappropriate_audio" and e.review_status != ReviewStatus.REJECTED
    ]

    # 1. Cross-modal corroboration between visual intimacy/nudity and non-verbal audio
    for ev in audio_nv:
        overlapping_vis = [
            v for v in vis_intimate
            if ev.start_s <= v.end_s + 1.5 and ev.end_s >= v.start_s - 1.5
        ]
        if overlapping_vis:
            boost = min(0.15, 0.08 + 0.05 * len(overlapping_vis))
            ev.confidence = round(min(0.99, ev.confidence + boost), 4)
            ev.metadata["multimodal_corroborated"] = True
            ev.metadata["corroborating_categories"] = sorted({v.category for v in overlapping_vis})
            if ev.uncertain and ev.confidence >= 0.65:
                ev.uncertain = False
                ev.uncertainty_reason = None

    for ev in vis_intimate:
        overlapping_aud = [
            a for a in audio_nv
            if ev.start_s <= a.end_s + 1.5 and ev.end_s >= a.start_s - 1.5
        ]
        if overlapping_aud:
            ev.confidence = round(min(0.99, ev.confidence + 0.08), 4)
            ev.metadata["multimodal_corroborated"] = True
            ev.metadata["audio_corroborated"] = True

    # 2. Assign narrative scene_id based on shot/scene boundaries for scene-level UI review
    cuts = sorted(scene_boundaries or [])
    for ev in events:
        scene_idx = 0
        for c in cuts:
            if c <= ev.start_s:
                scene_idx += 1
            else:
                break
        ev.metadata.setdefault("scene_id", scene_idx)

    # 3. Reconcile duplicate profanity events across subtitle & acoustic detectors
    non_prof = [e for e in events if e.category != "profanity"]
    prof_evs = sorted([e for e in events if e.category == "profanity"], key=lambda e: (e.start_s, -e.confidence))
    reconciled_prof: list[EventRecord] = []
    for ev in prof_evs:
        dup = False
        for kept in reconciled_prof:
            if ev.start_s <= kept.end_s + 0.35 and ev.end_s >= kept.start_s - 0.35:
                # Merge provenance & expand interval conservatively to union
                kept.start_s = round(min(kept.start_s, ev.start_s), 3)
                kept.end_s = round(max(kept.end_s, ev.end_s), 3)
                kept.confidence = round(max(kept.confidence, ev.confidence), 4)
                sources = set(kept.metadata.get("fused_sources") or [kept.source_model])
                sources.add(ev.source_model)
                kept.metadata["fused_sources"] = sorted(sources)
                dup = True
                break
        if not dup:
            reconciled_prof.append(ev)

    # 4. Hierarchical Scene Intelligence: synthesize persistent scene-level sexual_activity
    #    events from sustained explicit anatomical tracks + corroborating audio/semantic cues
    all_events = non_prof + reconciled_prof
    inferred_dur = duration_s or (max((e.end_s for e in all_events), default=0.0) + 0.5)
    if all_events and inferred_dur > 0:
        sample_ev = all_events[0]
        existing_hier = [
            e for e in all_events
            if e.category == "sexual_activity" and e.source_model == "hierarchical_scene_intelligence"
        ]
        if not existing_hier:
            scene_evs = build_hierarchical_scene_events(
                events=all_events,
                media_id=sample_ev.media_id,
                run_id=sample_ev.run_id,
                duration_s=inferred_dur,
                scene_boundaries=cuts,
                conservative_scene_protection=conservative_scene_protection,
            )
            all_events.extend(scene_evs)

    return sorted(all_events, key=lambda e: (e.start_s, e.end_s))
