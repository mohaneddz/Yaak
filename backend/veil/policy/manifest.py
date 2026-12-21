from __future__ import annotations

from veil.models import (
    AnalysisRunRecord,
    AudioAction,
    AudioOperation,
    CoverageReport,
    EditManifest,
    EventRecord,
    MediaItem,
    PolicyAction,
    PolicyRecord,
    ReviewStatus,
    SubtitleAction,
    SubtitleOperation,
    TimeInterval,
    TrackedBox,
    VisualMethod,
    VisualOperation,
    VisualTarget,
)


def merge_intervals(intervals: list[TimeInterval], eps: float = 0.02) -> list[TimeInterval]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda i: (i.start_s, i.end_s))
    merged: list[TimeInterval] = [TimeInterval(start_s=ordered[0].start_s, end_s=ordered[0].end_s)]
    for iv in ordered[1:]:
        if iv.start_s <= merged[-1].end_s + eps:
            merged[-1].end_s = max(merged[-1].end_s, iv.end_s)
        else:
            merged.append(TimeInterval(start_s=iv.start_s, end_s=iv.end_s))
    return merged


def compute_keep_segments(duration_s: float, skip_intervals: list[TimeInterval]) -> list[TimeInterval]:
    merged_skips = merge_intervals(skip_intervals)
    keeps: list[TimeInterval] = []
    cursor = 0.0
    for sk in merged_skips:
        s = max(0.0, min(sk.start_s, duration_s))
        e = max(0.0, min(sk.end_s, duration_s))
        if s > cursor + 0.01:
            keeps.append(TimeInterval(start_s=round(cursor, 3), end_s=round(s, 3)))
        cursor = max(cursor, e)
    if duration_s > cursor + 0.01:
        keeps.append(TimeInterval(start_s=round(cursor, 3), end_s=round(duration_s, 3)))
    return keeps


def compute_coverage_report(
    media: MediaItem,
    runs: list[AnalysisRunRecord],
    events: list[EventRecord],
) -> CoverageReport:
    """
    Compute analyzed vs. unanalyzed timeline intervals from recorded runs, along with
    honest provenance (which detectors/modes/sample rates actually ran).
    Never implies perfect detection or treats unanalyzed ranges as safe.
    """
    raw_analyzed: list[TimeInterval] = []
    detectors_used: set[str] = set()
    modes_used: set[str] = set()
    max_fps: float | None = None

    for run in runs:
        if run.status in ("completed", "cancelled"):
            detectors_used.add(run.detector_id)
            mode_val = run.settings.get("analysis_mode")
            if isinstance(mode_val, str):
                modes_used.add(mode_val)
            fps_val = run.settings.get("sample_fps")
            if isinstance(fps_val, (int, float)):
                max_fps = max(max_fps or 0.0, float(fps_val))
            if run.analyzed_intervals:
                raw_analyzed.extend(run.analyzed_intervals)
            elif run.status == "completed":
                raw_analyzed.append(TimeInterval(start_s=0.0, end_s=media.duration_s))

    analyzed = merge_intervals(raw_analyzed)
    unanalyzed = compute_keep_segments(media.duration_s, analyzed)
    analyzed_dur = sum(iv.end_s - iv.start_s for iv in analyzed)
    ratio = round(min(1.0, analyzed_dur / max(0.001, media.duration_s)), 4)
    fully_scanned = len(unanalyzed) == 0 and len(analyzed) > 0
    uncertain_ids = [
        ev.id for ev in events if ev.uncertain and ev.review_status == ReviewStatus.PENDING
    ]

    det_list = sorted(detectors_used)
    mode_list = sorted(modes_used)
    if not analyzed:
        summary = "Not yet scanned — unverified"
    else:
        pct = int(round(ratio * 100))
        detail_parts: list[str] = []
        if mode_list:
            detail_parts.append("/".join(mode_list))
        if max_fps is not None:
            detail_parts.append(f"{max_fps:g} fps")
        elif det_list:
            detail_parts.append("subtitles/audio only")
        meta_str = f" ({' · '.join(detail_parts)})" if detail_parts else ""
        if fully_scanned:
            summary = f"Scanned {pct}%{meta_str} — sampled, not guaranteed"
        else:
            summary = f"Partially scanned {pct}%{meta_str} — {len(unanalyzed)} unverified gap(s)"

    return CoverageReport(
        media_id=media.id,
        duration_s=media.duration_s,
        analyzed_intervals=analyzed,
        unanalyzed_intervals=unanalyzed,
        uncertain_event_ids=uncertain_ids,
        analyzed_ratio=ratio,
        fully_analyzed=fully_scanned,
        detectors_used=det_list,
        modes_used=mode_list,
        max_sample_fps=max_fps,
        coverage_summary=summary,
    )


def compile_edit_manifest(
    media: MediaItem,
    events: list[EventRecord],
    policy: PolicyRecord,
    runs: list[AnalysisRunRecord] | None = None,
) -> EditManifest:
    """
    Compile detected events + user review state + policy rules into a deterministic,
    non-destructive EditManifest. Original media is never modified.

    Handles uncertain events conservatively via rule.uncertain_action and records
    unanalyzed intervals so gaps in coverage are always explicit.
    """
    visual_ops: list[VisualOperation] = []
    audio_ops: list[AudioOperation] = []
    subtitle_ops: list[SubtitleOperation] = []
    raw_skips: list[TimeInterval] = []
    manual_review_ids: list[str] = []
    uncertain_ids: list[str] = []

    for ev in events:
        if ev.review_status == ReviewStatus.REJECTED:
            continue

        rule = policy.rules.get(ev.category)
        if rule is None:
            continue

        if ev.review_status == ReviewStatus.PENDING and not rule.include_pending:
            continue

        if rule.enabled is False and rule.action == PolicyAction.IGNORE:
            continue

        is_uncertain_active = ev.uncertain and ev.review_status == ReviewStatus.PENDING
        use_uncertain_override = False
        if is_uncertain_active:
            uncertain_ids.append(ev.id)
            action = rule.uncertain_action
            use_uncertain_override = True
        else:
            if ev.review_status != ReviewStatus.CONFIRMED and ev.confidence < rule.min_confidence:
                # Below threshold: route to uncertain_action conservatively instead of silently ignoring
                if rule.uncertain_action == PolicyAction.IGNORE:
                    continue
                uncertain_ids.append(ev.id)
                action = rule.uncertain_action
                use_uncertain_override = True
            else:
                action = rule.action

        start_s = round(max(0.0, ev.start_s - rule.padding_s), 3)
        end_s = round(min(media.duration_s, ev.end_s + rule.padding_s), 3)
        if end_s <= start_s:
            continue

        if action == PolicyAction.MANUAL_REVIEW:
            if ev.review_status == ReviewStatus.PENDING:
                manual_review_ids.append(ev.id)
            continue

        # Resolve decoupled target, method, audio_action, and subtitle_action
        if use_uncertain_override:
            if action == PolicyAction.IGNORE:
                continue
            from veil.models import _LEGACY_TO_DECOUPLED
            v_target, v_method, a_act, s_act = _LEGACY_TO_DECOUPLED.get(
                action,
                (VisualTarget.NONE, VisualMethod.NONE, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
            )
        else:
            v_target = rule.visual_target or VisualTarget.NONE
            v_method = rule.visual_method or VisualMethod.NONE
            a_act = rule.audio_action or AudioAction.ORIGINAL
            s_act = rule.subtitle_action or SubtitleAction.ORIGINAL

        if (
            v_method == VisualMethod.NONE
            and a_act == AudioAction.ORIGINAL
            and s_act == SubtitleAction.ORIGINAL
        ):
            continue

        # 1. Visual / Skip operation
        if v_method == VisualMethod.SKIP_INTERVAL:
            raw_skips.append(TimeInterval(start_s=start_s, end_s=end_s))
        elif v_method != VisualMethod.NONE and v_target != VisualTarget.NONE:
            effective_target = v_target
            # Conservative fallback in strict/maximum profiles if person localization is unreliable
            is_strict_policy = policy.id in ("strict", "maximum")
            if (
                is_strict_policy
                and effective_target in (VisualTarget.ENTIRE_PERSON, VisualTarget.ENTIRE_BODY)
                and ev.metadata.get("localization_reliable") is False
            ):
                effective_target = VisualTarget.ENTIRE_FRAME

            if effective_target == VisualTarget.ENTIRE_FRAME:
                chosen_regions: list[TrackedBox] = []
            elif effective_target == VisualTarget.ENTIRE_BODY:
                body_raw = ev.metadata.get("body_regions")
                person_raw = ev.metadata.get("person_regions")
                if body_raw:
                    chosen_regions = [TrackedBox(**b) if isinstance(b, dict) else b for b in body_raw]
                elif person_raw:
                    chosen_regions = [TrackedBox(**b) if isinstance(b, dict) else b for b in person_raw]
                elif ev.tracked_regions:
                    from veil.processing.tracker import expand_tracked_box
                    chosen_regions = [
                        expand_tracked_box(b, margin_pct=0.38, margin_px=20, frame_width=media.width, frame_height=media.height)
                        for b in ev.tracked_regions
                    ]
                else:
                    chosen_regions = []
            elif effective_target == VisualTarget.ENTIRE_PERSON:
                person_raw = ev.metadata.get("person_regions")
                if person_raw:
                    chosen_regions = [TrackedBox(**b) if isinstance(b, dict) else b for b in person_raw]
                elif ev.tracked_regions:
                    from veil.processing.tracker import expand_tracked_box
                    chosen_regions = [
                        expand_tracked_box(b, margin_pct=0.45, margin_px=24, frame_width=media.width, frame_height=media.height)
                        for b in ev.tracked_regions
                    ]
                else:
                    chosen_regions = []
            else:
                chosen_regions = ev.tracked_regions

            # Map back to closest legacy PolicyAction for downstream compatibility
            if effective_target == VisualTarget.ENTIRE_FRAME:
                vis_legacy = (
                    PolicyAction.OBSCURE_FRAME
                    if v_method in (VisualMethod.BLUR, VisualMethod.PIXELATE)
                    else PolicyAction.COVER_FRAME
                )
            elif effective_target in (VisualTarget.ENTIRE_PERSON, VisualTarget.ENTIRE_BODY):
                vis_legacy = (
                    PolicyAction.BLUR_PERSON
                    if v_method in (VisualMethod.BLUR, VisualMethod.PIXELATE)
                    else PolicyAction.COVER_PERSON
                )
            else:
                vis_legacy = (
                    PolicyAction.BLUR_REGION
                    if v_method in (VisualMethod.BLUR, VisualMethod.PIXELATE)
                    else PolicyAction.COVER_REGION
                )

            cover_col = "black" if v_method == VisualMethod.BLACKOUT else rule.cover_color
            visual_ops.append(
                VisualOperation(
                    event_id=ev.id,
                    category=ev.category,
                    action=vis_legacy,
                    target=effective_target,
                    method=v_method,
                    start_s=start_s,
                    end_s=end_s,
                    blur_strength=rule.blur_strength,
                    cover_color=cover_col,
                    region_margin_pct=rule.region_margin_pct,
                    region_margin_px=rule.region_margin_px,
                    regions=chosen_regions,
                )
            )

        # 2. Independent Audio operation (can run alongside visual censorship!)
        if a_act in (AudioAction.MUTE, AudioAction.BLEEP):
            audio_ops.append(
                AudioOperation(
                    event_id=ev.id,
                    category=ev.category,
                    action=PolicyAction.BLEEP_AUDIO if a_act == AudioAction.BLEEP else PolicyAction.MUTE_AUDIO,
                    start_s=start_s,
                    end_s=end_s,
                    bleep_freq_hz=rule.bleep_freq_hz,
                )
            )

        # 3. Independent Subtitle operation (can run alongside audio/visual censorship!)
        if s_act in (SubtitleAction.REDACT, SubtitleAction.REPLACE):
            matched_terms = ev.metadata.get("matched_terms") or []
            matched_text = "|".join(matched_terms) if matched_terms else None
            rep_txt = "███" if s_act == SubtitleAction.REDACT else rule.replacement_text
            subtitle_ops.append(
                SubtitleOperation(
                    event_id=ev.id,
                    category=ev.category,
                    start_s=start_s,
                    end_s=end_s,
                    matched_text=matched_text,
                    replacement_text=rep_txt,
                )
            )

    skip_intervals = merge_intervals(raw_skips)
    keep_segments = compute_keep_segments(media.duration_s, skip_intervals)
    expected_duration = round(sum(seg.end_s - seg.start_s for seg in keep_segments), 3)

    unanalyzed: list[TimeInterval] = []
    if runs is not None:
        cov = compute_coverage_report(media, runs, events)
        unanalyzed = cov.unanalyzed_intervals

    return EditManifest(
        media_id=media.id,
        source_path=media.file_path,
        source_fingerprint=media.fingerprint,
        source_duration_s=media.duration_s,
        policy_id=policy.id,
        policy_name=policy.name,
        visual_ops=visual_ops,
        audio_ops=audio_ops,
        subtitle_ops=subtitle_ops,
        skip_intervals=skip_intervals,
        keep_segments=keep_segments,
        manual_review_event_ids=manual_review_ids,
        uncertain_event_ids=sorted(set(uncertain_ids)),
        unanalyzed_intervals=unanalyzed,
        expected_output_duration_s=expected_duration,
    )
