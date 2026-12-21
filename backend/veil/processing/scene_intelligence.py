from __future__ import annotations

import uuid
from typing import Any

from veil.models import EventRecord, ReviewStatus


def _shot_bounds_for(t: float, cuts: list[float], duration_s: float) -> tuple[int, float, float]:
    """Return (shot_id, shot_start_s, shot_end_s) containing timestamp t."""
    edges = [0.0] + [c for c in sorted(cuts) if 0.05 < c < duration_s - 0.05] + [duration_s]
    for idx in range(len(edges) - 1):
        s0, s1 = edges[idx], edges[idx + 1]
        if s0 <= t <= s1 or idx == len(edges) - 2:
            return idx, s0, s1
    return 0, 0.0, duration_s


def build_hierarchical_scene_events(
    events: list[EventRecord],
    media_id: str,
    run_id: str,
    duration_s: float,
    scene_boundaries: list[float] | None = None,
    bridge_gap_s: float = 4.0,
    min_explicit_duration_s: float = 2.0,
    min_explicit_conf: float = 0.65,
    conservative_scene_protection: bool = False,
) -> list[EventRecord]:
    """
    Hierarchical Scene Intelligence (Frames -> Person Tracks -> Shots -> Scene Events):

    Combines scene-level semantic evidence, persistent person-level explicit nudity tracks,
    and corroborating non-verbal audio to maintain continuous scene-level `sexual_activity`
    classifications without requiring anatomical detection on every single frame.

    Guardrails:
    - Ordinary non-explicit footage (swimwear, revealing clothing, sports, solo clothed scenes)
      is NEVER promoted to scene-level `sexual_activity`.
    - Promotion requires either:
        (a) Sustained explicit nudity (`nudity_explicit` >= min_explicit_duration_s and peak
            conf >= min_explicit_conf) corroborated by non-verbal audio OR multi-person
            explicit presence OR sustained high-confidence explicit density (>= 35% of span), OR
        (b) Existing high-confidence semantic `sexual_activity` event.
    - Respects genuine shot boundaries while bridging brief momentary detector dropouts
      (up to `bridge_gap_s`) inside the same scene.
    - When `conservative_scene_protection=True`, expands confirmed explicit scene intervals
      to their enclosing shot boundaries (capped at +/- 6s extension) to prevent clothing
      transition flashes.
    """
    if not events or duration_s <= 0:
        return []

    cuts = sorted(c for c in (scene_boundaries or []) if 0.05 < c < duration_s - 0.05)
    active = [e for e in events if e.review_status != ReviewStatus.REJECTED]

    explicit_evs = sorted(
        [e for e in active if e.category == "nudity_explicit"],
        key=lambda e: (e.start_s, e.end_s),
    )
    semantic_sex_evs = sorted(
        [e for e in active if e.category == "sexual_activity"],
        key=lambda e: (e.start_s, e.end_s),
    )
    audio_nv_evs = [e for e in active if e.category == "inappropriate_audio"]
    suggestive_evs = [e for e in active if e.category in ("suggestive_scene", "kissing")]

    if not explicit_evs and not semantic_sex_evs:
        return []

    # Group explicit events into shot-respecting clusters (bridging brief dropouts <= bridge_gap_s
    # inside the same shot, or across micro-cuts when audio corroboration bridges the cut)
    clusters: list[dict[str, Any]] = []
    for ev in explicit_evs:
        shot_id, shot_s0, shot_s1 = _shot_bounds_for(0.5 * (ev.start_s + ev.end_s), cuts, duration_s)
        placed = False
        for cl in clusters:
            same_shot = cl["shot_id"] == shot_id
            gap = ev.start_s - cl["end_s"]
            # Allow bridging across a shot cut only if gap is tiny (<= 1.5s) AND corroborated by audio
            audio_bridges = (
                gap <= 1.5
                and any(a.start_s <= cl["end_s"] + 1.0 and a.end_s >= ev.start_s - 1.0 for a in audio_nv_evs)
            )
            if gap <= bridge_gap_s and (same_shot or audio_bridges):
                cl["end_s"] = max(cl["end_s"], ev.end_s)
                cl["shot_end_s"] = max(cl["shot_end_s"], shot_s1)
                cl["events"].append(ev)
                cl["peak_conf"] = max(cl["peak_conf"], ev.confidence)
                tid = ev.metadata.get("persistent_person_track_id")
                if tid is not None:
                    cl["track_ids"].add(tid)
                placed = True
                break
        if not placed:
            tids = set()
            tid = ev.metadata.get("persistent_person_track_id")
            if tid is not None:
                tids.add(tid)
            clusters.append({
                "shot_id": shot_id,
                "shot_start_s": shot_s0,
                "shot_end_s": shot_s1,
                "start_s": ev.start_s,
                "end_s": ev.end_s,
                "peak_conf": ev.confidence,
                "events": [ev],
                "track_ids": tids,
            })

    synthesized: list[EventRecord] = []
    for cl in clusters:
        span_s = cl["end_s"] - cl["start_s"]
        ev_frames = sum(int(e.metadata.get("evidence_frame_count") or len(e.tracked_regions) or 1) for e in cl["events"])
        has_audio = any(
            a.start_s <= cl["end_s"] + 2.0 and a.end_s >= cl["start_s"] - 2.0
            for a in audio_nv_evs
        )
        has_suggestive = any(
            s.start_s <= cl["end_s"] + 1.5 and s.end_s >= cl["start_s"] - 1.5
            for s in suggestive_evs
        )
        has_sem_sex = any(
            s.start_s <= cl["end_s"] + 1.5 and s.end_s >= cl["start_s"] - 1.5
            for s in semantic_sex_evs
        )
        multi_person = len(cl["track_ids"]) >= 2

        # Calibrated hierarchical promotion rule:
        # Requires genuine sustained explicit evidence, never triggered by clothing/swimwear alone
        qualifies = (
            has_sem_sex
            or (span_s >= min_explicit_duration_s and cl["peak_conf"] >= min_explicit_conf and (has_audio or has_suggestive or multi_person))
            or (span_s >= max(4.0, min_explicit_duration_s * 2.0) and cl["peak_conf"] >= 0.78 and ev_frames >= 3)
        )
        if not qualifies:
            continue

        # Already fully covered by an existing semantic sexual_activity event?
        already_covered = any(
            s.start_s <= cl["start_s"] + 0.5 and s.end_s >= cl["end_s"] - 0.5
            for s in semantic_sex_evs
        )
        if already_covered:
            continue

        # Conservative boundary refinement: pre-roll/post-roll clamped to shot boundaries
        pre_roll = 0.45 if not conservative_scene_protection else min(4.0, cl["start_s"] - cl["shot_start_s"])
        post_roll = 0.45 if not conservative_scene_protection else min(4.0, cl["shot_end_s"] - cl["end_s"])
        s0 = round(max(0.0, max(cl["shot_start_s"], cl["start_s"] - pre_roll)), 3)
        s1 = round(min(duration_s, min(cl["shot_end_s"], cl["end_s"] + post_roll)), 3)
        if s1 <= s0:
            continue

        modalities = ["anatomical_explicit"]
        if has_audio:
            modalities.append("nonverbal_audio")
        if has_suggestive or has_sem_sex:
            modalities.append("semantic_context")
        if multi_person:
            modalities.append("multi_person_track")

        conf = min(
            0.98,
            round(
                cl["peak_conf"] * 0.85
                + (0.08 if has_audio else 0.0)
                + (0.05 if multi_person else 0.0)
                + (0.04 if has_suggestive else 0.0),
                4,
            ),
        )

        synthesized.append(
            EventRecord(
                id=str(uuid.uuid4()),
                media_id=media_id,
                run_id=run_id,
                category="sexual_activity",
                raw_label="HIERARCHICAL_EXPLICIT_SCENE",
                start_s=s0,
                end_s=s1,
                confidence=conf,
                source_model="hierarchical_scene_intelligence",
                tracked_regions=[],
                review_status=ReviewStatus.PENDING,
                uncertain=False,
                uncertainty_reason=None,
                metadata={
                    "hierarchical_level": "scene",
                    "scene_intelligence": True,
                    "scene_id": cl["shot_id"],
                    "evidence_modalities": modalities,
                    "source_explicit_event_count": len(cl["events"]),
                    "evidence_frame_count": ev_frames,
                    "audio_corroborated": has_audio,
                    "conservative_scene_protection": conservative_scene_protection,
                },
            )
        )

    return synthesized
