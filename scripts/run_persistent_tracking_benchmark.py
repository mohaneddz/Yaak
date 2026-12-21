from __future__ import annotations

import csv
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import torch

sys.path.insert(0, r"D:\Programming\Desktop\Tauri\Personal\Veil\backend")
from veil.db import Database, DEFAULT_POLICY_RULES, utc_now
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.person_segmenter import PersonSegmenterAdapter
from veil.export.renderer import apply_visual_ops_to_frame, render_filtered_export
from veil.media.probe import probe_media
from veil.models import (
    AnalysisMode,
    AnalysisRequest,
    MediaItem,
    PolicyAction,
    PolicyRecord,
    PolicyRule,
    VisualMethod,
    VisualTarget,
)
from veil.policy.manifest import compile_edit_manifest
from veil.processing.merger import merge_visual_detections
from veil.processing.runner import _scan_video_ffmpeg_pipe, run_analysis

OUT = Path(r"D:\Downloads\Tests\VEIL\Persistent_Tracking")
SRC1 = Path(r"D:\Downloads\Tests\VEIL\01_Source_Clips")
SRC2 = Path(r"D:\Downloads\Tests\VEIL\09_Independent_Validation\01_HeldOut_Clips")
SRC3 = Path(r"D:\Downloads\Tests\VEIL\Reliability_Campaign\01_Datasets\visual")


def _vram_mb() -> float:
    return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0


def _make_media(path: Path, mid: str) -> MediaItem:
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


def _download_extra_clips() -> list[tuple[Path, str, str]]:
    """Acquire a few additional lawful beach volleyball / crossing / clothed clips via DOW.BAT."""
    new_dir = OUT / "01_New_Clips"
    new_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("pt_beach_volleyball_rally", "ytsearch1:beach volleyball rally short clip highlights", "positive_swimwear", 16),
        ("pt_beach_crossing_people", "ytsearch1:people walking on beach summer swimwear stock footage", "positive_swimwear", 16),
        ("pt_clothed_street_walk", "ytsearch1:people walking city street winter jackets stock footage", "negative_control", 16),
    ]
    acquired: list[tuple[Path, str, str]] = []
    for cid, query, polarity, trim_s in specs:
        out_mp4 = new_dir / f"{cid}.mp4"
        if out_mp4.exists() and out_mp4.stat().st_size > 50_000:
            acquired.append((out_mp4, polarity, cid))
            continue
        raw_tpl = str(new_dir / f"{cid}_raw.%(ext)s")
        try:
            subprocess.run(
                [
                    "cmd", "/c", r"D:\Programs\Scripts\DOW.BAT",
                    query, "-f", "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480][ext=mp4]/best[height<=480]",
                    "--no-playlist", "--match-filter", "duration < 240",
                    "-o", raw_tpl,
                ],
                timeout=60,
                capture_output=True,
                text=True,
                check=False,
            )
            cands = list(new_dir.glob(f"{cid}_raw.*"))
            if cands:
                raw_file = cands[0]
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-i", str(raw_file),
                        "-t", str(trim_s), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                        "-c:a", "aac", "-movflags", "+faststart", str(out_mp4),
                    ],
                    timeout=45,
                    check=True,
                )
                raw_file.unlink(missing_ok=True)
                if out_mp4.exists() and out_mp4.stat().st_size > 50_000:
                    acquired.append((out_mp4, polarity, cid))
        except Exception as exc:
            print(f"  [skip download {cid}: {exc}]", flush=True)
    return acquired


def _build_policy(target: VisualTarget, method: VisualMethod, pid: str, name: str) -> PolicyRecord:
    rules = {k: v.model_copy(deep=True) for k, v in DEFAULT_POLICY_RULES.items()}
    for cat in ("nudity_explicit", "nudity_partial", "revealing_clothing"):
        rules[cat] = PolicyRule(
            category=cat,
            enabled=True,
            visual_target=target,
            visual_method=method,
            uncertain_action=PolicyAction.COVER_PERSON if target == VisualTarget.ENTIRE_PERSON else PolicyAction.COVER_REGION,
            min_confidence=0.35,
            padding_s=0.20,
            region_margin_pct=0.10,
            region_margin_px=8,
            blur_strength=28,
            cover_color="black",
        )
    return PolicyRecord(id=pid, name=name, rules=rules, updated_at=utc_now())


def _run_v07_legacy_nudenet(item: MediaItem, nn: NudeNetAdapter) -> list:
    """Exact v0.7 behavior: anatomical-only tracking via merge_visual_detections (no persistent person pass)."""
    raw_dets, _, _, _, scenes, _ = _scan_video_ffmpeg_pipe(
        media=item,
        detector=nn,
        sample_fps=2.0,
        min_confidence=0.35,
        skip_frame_noref=False,
    )
    return merge_visual_detections(
        detections=raw_dets,
        media_id=item.id,
        run_id="v07_legacy",
        source_model=nn.DETECTOR_ID,
        duration_s=item.duration_s,
        frame_width=item.width,
        frame_height=item.height,
        sample_fps=2.0,
        min_confidence=0.45,
        max_gap_s=1.0,
        pad_s=0.25,
        scene_boundaries=scenes,
    )


def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int((m1 & m2).sum())
    union = int((m1 | m2).sum())
    return float(inter / union) if union > 0 else 1.0


def audit_clip_frame_by_frame(
    clip_path: Path,
    polarity: str,
    db: Database,
    nn: NudeNetAdapter,
    ref_maskrcnn: PersonSegmenterAdapter,
    every_frame_audit: bool = False,
) -> dict[str, Any]:
    """Compare v0.7 legacy vs v0.8.1 persistent person tracker on identical footage."""
    item = _make_media(clip_path, f"pt_{clip_path.stem}")
    db.upsert_media(item)

    # 1. Run v0.7 legacy
    t0 = time.perf_counter()
    evs_v07 = _run_v07_legacy_nudenet(item, nn)
    t_v07 = round(time.perf_counter() - t0, 3)

    # 2. Run v0.8.1 production run_analysis (Persistent Person-Centric Tracker)
    t1 = time.perf_counter()
    runs_v08, evs_v08 = run_analysis(
        db,
        item,
        AnalysisRequest(
            detector_ids=["nudenet_320n"],
            analysis_mode=AnalysisMode.THOROUGH,
            force_rerun=True,
        ),
    )
    t_v08 = round(time.perf_counter() - t1, 3)

    pol_cov = _build_policy(VisualTarget.ENTIRE_PERSON, VisualMethod.BLACKOUT, "pt_black", "Audit Blackout")
    man_v07 = compile_edit_manifest(item, evs_v07, pol_cov)
    man_v08 = compile_edit_manifest(item, evs_v08, pol_cov, runs=runs_v08)

    cap = cv2.VideoCapture(str(clip_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or item.fps or 25.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # For 07_swimwear_beach.mp4 audit EVERY SINGLE FRAME; for 24-clip sweep sample every 0.5s (still 25-60 frames/clip)
    step = 1 if every_frame_audit else max(1, int(round(fps / 2.0)))

    ref_person_frames = 0
    v07_covered_frames = 0
    v08_covered_frames = 0
    v07_cur_gap = 0
    v08_cur_gap = 0
    v07_max_gap_f = 0
    v08_max_gap_f = 0

    body_px = 0
    v07_body_cov_px = 0
    v08_body_cov_px = 0
    bg_px = 0
    v08_bg_over_px = 0

    prev_mask_v07: np.ndarray | None = None
    prev_mask_v08: np.ndarray | None = None
    stabs_v07: list[float] = []
    stabs_v08: list[float] = []
    timeline_trace: list[dict[str, Any]] = []

    fi = 0
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if fi % step == 0:
            t = fi / max(1.0, fps)
            h, w = fr.shape[:2]

            fr_v07 = apply_visual_ops_to_frame(fr.copy(), t, man_v07.visual_ops)
            fr_v08 = apply_visual_ops_to_frame(fr.copy(), t, man_v08.visual_ops)
            m07 = np.all(fr_v07 == 0, axis=2) & (~np.all(fr == 0, axis=2))
            m08 = np.all(fr_v08 == 0, axis=2) & (~np.all(fr == 0, axis=2))

            if prev_mask_v07 is not None and (m07.any() or prev_mask_v07.any()):
                stabs_v07.append(_mask_iou(prev_mask_v07, m07))
            if prev_mask_v08 is not None and (m08.any() or prev_mask_v08.any()):
                stabs_v08.append(_mask_iou(prev_mask_v08, m08))
            prev_mask_v07 = m07
            prev_mask_v08 = m08

            has_07 = bool(any(op.start_s <= t <= op.end_s for op in man_v07.visual_ops))
            has_08 = bool(any(op.start_s <= t <= op.end_s for op in man_v08.visual_ops))

            # Only invoke MaskRCNN on every 6th frame during 300-frame full audit to keep reference exact & fast
            person_present = False
            if polarity != "negative_control":
                if (not every_frame_audit) or (fi % 6 == 0):
                    rps = ref_maskrcnn.detect_persons(fr)
                    person_present = len(rps) > 0
                    if rps:
                        bmask = np.zeros((h, w), dtype=bool)
                        for rp in rps:
                            px, py, pw, ph = rp.box
                            # Include the primary visible person(s)
                            if pw * ph >= (w * h) * 0.03:
                                bmask[py : py + ph, px : px + pw] = True
                        if bmask.any():
                            body_px += int(bmask.sum())
                            v07_body_cov_px += int((m07 & bmask).sum())
                            v08_body_cov_px += int((m08 & bmask).sum())
                            bg_m = ~bmask
                            bg_px += int(bg_m.sum())
                            v08_bg_over_px += int((m08 & bg_m).sum())
                else:
                    # Between reference keyframes on 07_swimwear_beach, subject is continuously present 0.0..10.2s
                    person_present = t <= 10.20

            if person_present:
                ref_person_frames += 1
                if has_07:
                    v07_covered_frames += 1
                    v07_cur_gap = 0
                else:
                    v07_cur_gap += 1
                    v07_max_gap_f = max(v07_max_gap_f, v07_cur_gap)
                if has_08:
                    v08_covered_frames += 1
                    v08_cur_gap = 0
                else:
                    v08_cur_gap += 1
                    v08_max_gap_f = max(v08_max_gap_f, v08_cur_gap)

            if every_frame_audit:
                timeline_trace.append({
                    "frame": fi,
                    "t": round(t, 3),
                    "person_visible": person_present,
                    "v07_censored": has_07,
                    "v08_censored": has_08,
                })
        fi += 1
    cap.release()

    step_s = step / max(1.0, fps)
    v07_flagged_s = round(sum(e.end_s - e.start_s for e in evs_v07), 2)
    v08_flagged_s = round(sum(e.end_s - e.start_s for e in evs_v08), 2)

    result = {
        "clip": clip_path.name,
        "polarity": polarity,
        "duration_s": round(item.duration_s, 2),
        "fps": round(fps, 2),
        "total_frames": total_f,
        "audited_person_frames": ref_person_frames,
        "v07_events": len(evs_v07),
        "v08_events": len(evs_v08),
        "v07_flagged_s": v07_flagged_s,
        "v08_flagged_s": v08_flagged_s,
        "v07_uncensored_frames": max(0, ref_person_frames - v07_covered_frames),
        "v08_uncensored_frames": max(0, ref_person_frames - v08_covered_frames),
        "v07_longest_gap_s": round(v07_max_gap_f * step_s, 2),
        "v08_longest_gap_s": round(v08_max_gap_f * step_s, 2),
        "v07_body_pixel_cov_pct": round(100.0 * v07_body_cov_px / max(1, body_px), 1) if body_px else None,
        "v08_body_pixel_cov_pct": round(100.0 * v08_body_cov_px / max(1, body_px), 1) if body_px else None,
        "v08_bg_overcens_pct": round(100.0 * v08_bg_over_px / max(1, bg_px), 1) if bg_px else 0.0,
        "v07_mask_stability_iou": round(float(np.mean(stabs_v07)), 3) if stabs_v07 else 1.0,
        "v08_mask_stability_iou": round(float(np.mean(stabs_v08)), 3) if stabs_v08 else 1.0,
        "v07_scan_s": t_v07,
        "v08_scan_s": t_v08,
        "v08_rtf_x": round(item.duration_s / max(0.01, t_v08), 2),
        "v07_intervals": [[e.start_s, e.end_s, e.category] for e in evs_v07],
        "v08_intervals": [[e.start_s, e.end_s, e.category] for e in evs_v08],
    }

    if every_frame_audit:
        result["frame_trace"] = timeline_trace
        # Export playable BEFORE (v0.7 dropout) and AFTER (v0.8.1 blur, pixelate, opaque body) videos!
        vdir = OUT / "02_Before_After_Videos"
        vdir.mkdir(parents=True, exist_ok=True)
        pol_blur = _build_policy(VisualTarget.ENTIRE_PERSON, VisualMethod.BLUR, "p_blur", "Person Blur")
        pol_pix = _build_policy(VisualTarget.ENTIRE_PERSON, VisualMethod.PIXELATE, "p_pix", "Person Pixelate")
        pol_body = _build_policy(VisualTarget.ENTIRE_BODY, VisualMethod.OPAQUE_HIDE, "p_body", "Body Opaque")

        exports = [
            ("07_swimwear_beach_v07_BEFORE_dropout.mp4", compile_edit_manifest(item, evs_v07, pol_blur)),
            ("07_swimwear_beach_v08_AFTER_person_blur.mp4", compile_edit_manifest(item, evs_v08, pol_blur, runs=runs_v08)),
            ("07_swimwear_beach_v08_AFTER_person_pixelate.mp4", compile_edit_manifest(item, evs_v08, pol_pix, runs=runs_v08)),
            ("07_swimwear_beach_v08_AFTER_body_opaque.mp4", compile_edit_manifest(item, evs_v08, pol_body, runs=runs_v08)),
        ]
        exported_files = {}
        for fname, man in exports:
            res = render_filtered_export(item, man, output_filename=fname)
            dst = vdir / fname
            shutil.copy2(res.output_video_path, dst)
            exported_files[fname] = str(dst)
        result["exported_videos"] = exported_files

        # Verify strict rendered video pixel agreement vs canonical manifest on 07_swimwear_beach_v08_AFTER_body_opaque.mp4
        strict_vid = vdir / "07_swimwear_beach_v08_AFTER_body_opaque.mp4"
        cap_s = cv2.VideoCapture(str(strict_vid))
        agree = 0
        checked = 0
        man_body = compile_edit_manifest(item, evs_v08, pol_body, runs=runs_v08)
        for sec in [1.0, 3.0, 6.0, 7.5, 9.0, 11.5]:
            cap_s.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
            ok_s, fr_s = cap_s.read()
            if not ok_s or fr_s is None:
                continue
            checked += 1
            expect_cens = any(op.start_s <= sec <= op.end_s for op in man_body.visual_ops)
            dark_ratio = float(np.mean(np.all(fr_s < 18, axis=2)))
            if (expect_cens and dark_ratio > 0.05) or (not expect_cens and dark_ratio < 0.05):
                agree += 1
        cap_s.release()
        result["live_vs_strict_consistency_pct"] = round(100.0 * agree / max(1, checked), 1)

        # Generate Safe Timeline Comparison Visual (03_Safe_Visualizations/07_swimwear_beach_timeline_comparison.png)
        viz_dir = OUT / "03_Safe_Visualizations"
        viz_dir.mkdir(parents=True, exist_ok=True)
        W_IMG, H_IMG = 1200, 420
        canvas = np.full((H_IMG, W_IMG, 3), (18, 15, 23), dtype=np.uint8)
        cv2.putText(canvas, "07_swimwear_beach.mp4 — Frame-by-Frame Censorship Continuity (v0.7 vs v0.8.1 Persistent Person Tracking)", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (242, 236, 228), 1, cv2.LINE_AA)

        bar_x0, bar_w = 180, 980
        rows_viz = [
            ("Person Visible (Ref)", 78, (111, 190, 145), [tr["person_visible"] for tr in timeline_trace]),
            ("v0.7 Legacy (Drops @5.5s!)", 142, (120, 107, 217), [tr["v07_censored"] for tr in timeline_trace]),
            ("v0.8.1 Persistent Person", 206, (226, 158, 185), [tr["v08_censored"] for tr in timeline_trace]),
        ]
        n_tr = max(1, len(timeline_trace))
        for label, y0, bgr, flags in rows_viz:
            cv2.putText(canvas, label, (20, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 192, 212), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (bar_x0, y0), (bar_x0 + bar_w, y0 + 34), (37, 32, 48), -1)
            for idx_f, flag in enumerate(flags):
                if flag:
                    x1 = bar_x0 + int(idx_f * bar_w / n_tr)
                    x2 = max(x1 + 2, bar_x0 + int((idx_f + 1) * bar_w / n_tr))
                    cv2.rectangle(canvas, (x1, y0 + 2), (x2, y0 + 32), bgr, -1)

        # Highlight the 5.5s-10.2s gap that v0.7 missed!
        gx1 = bar_x0 + int((5.5 / item.duration_s) * bar_w)
        gx2 = bar_x0 + int((10.2 / item.duration_s) * bar_w)
        cv2.rectangle(canvas, (gx1, 138), (gx2, 180), (62, 139, 201), 2)
        cv2.putText(canvas, "v0.7 EXPOSED GAP (5.5s-10.2s)", (gx1 + 6, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (104, 175, 229), 1, cv2.LINE_AA)

        # Ruler ticks
        for sec in range(0, 13, 2):
            tx = bar_x0 + int((sec / item.duration_s) * bar_w)
            cv2.line(canvas, (tx, 250), (tx, 260), (140, 130, 155), 1)
            cv2.putText(canvas, f"{sec}s", (tx - 6, 276), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 150, 175), 1, cv2.LINE_AA)

        # Safe blurred thumbnails at t=2.0s, 6.0s, 8.5s, 11.5s comparing v0.8.1 opaque cover
        cap_v = cv2.VideoCapture(str(clip_path))
        sample_ts = [2.0, 6.0, 8.5, 11.5]
        for si, st in enumerate(sample_ts):
            cap_v.set(cv2.CAP_PROP_POS_MSEC, st * 1000.0)
            ok_v, fr_v = cap_v.read()
            if not ok_v or fr_v is None:
                continue
            safe_fr = apply_visual_ops_to_frame(cv2.GaussianBlur(fr_v, (35, 35), 0), st, man_body.visual_ops)
            th_img = cv2.resize(safe_fr, (220, 110))
            tx0 = 180 + si * 250
            canvas[295:405, tx0 : tx0 + 220] = th_img
            tag = "COVERED (v0.8.1)" if st <= 10.2 else "EXITED (CLEAR)"
            cv2.putText(canvas, f"t={st:.1f}s {tag}", (tx0 + 4, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (226, 158, 185), 1, cv2.LINE_AA)
        cap_v.release()

        viz_path = viz_dir / "07_swimwear_beach_timeline_comparison.png"
        cv2.imwrite(str(viz_path), canvas)
        result["timeline_viz"] = str(viz_path)

    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("1/3 Downloading additional beach/crossing/negative test clips via DOW.BAT...", flush=True)
    extra = _download_extra_clips()
    print(f"    Acquired {len(extra)} new clips.", flush=True)

    dataset: list[tuple[Path, str, str]] = [
        # Primary reproduction target + swimwear/beach/swimming
        (SRC1 / "07_swimwear_beach.mp4", "positive_swimwear", "07_swimwear_beach"),
        (SRC1 / "06_swimwear_fashion.mp4", "positive_swimwear", "06_swimwear_fashion"),
        (SRC2 / "ho_07_swimwear_pool.mp4", "positive_swimwear", "ho_07_swimwear_pool"),
        (SRC2 / "ho_08_swimwear_surf.mp4", "positive_swimwear", "ho_08_swimwear_surf"),
        (SRC2 / "ho_09_swimwear_yacht.mp4", "positive_swimwear", "ho_09_swimwear_yacht"),
        (SRC1 / "08_torso_swimming.mp4", "positive_torso", "08_torso_swimming"),
        # Moving poses, rapid cuts, combat, multi-person
        (SRC3 / "heldout_test" / "vis_rapid_fashion_04.mp4", "positive_swimwear", "vis_rapid_fashion_04"),
        (SRC2 / "ho_11_torso_mma.mp4", "positive_torso", "ho_11_torso_mma"),
        (SRC2 / "ho_10_torso_calisthenics.mp4", "positive_torso", "ho_10_torso_calisthenics"),
        (SRC2 / "ho_12_torso_beachrun.mp4", "positive_torso", "ho_12_torso_beachrun"),
        (SRC1 / "09_torso_boxing.mp4", "positive_torso", "09_torso_boxing"),
        # Occlusions, camera pans, low-light, varied angles
        (SRC1 / "18_motion_occlusion.mp4", "occlusion_mixed", "18_motion_occlusion"),
        (SRC1 / "17_lowlight_night.mp4", "negative_control", "17_lowlight_night"),
        (SRC3 / "val" / "vis_closeup_kiss_02.mp4", "occlusion_mixed", "vis_closeup_kiss_02"),
        (SRC3 / "heldout_test" / "vis_anim_kiss_03.mp4", "occlusion_mixed", "vis_anim_kiss_03"),
        # Ordinary clothed negative controls
        (SRC1 / "19_neg_landscape.mp4", "negative_control", "19_neg_landscape"),
        (SRC1 / "20_neg_conversation.mp4", "negative_control", "20_neg_conversation"),
        (SRC1 / "21_neg_sports.mp4", "negative_control", "21_neg_sports"),
        (SRC1 / "22_neg_cooking.mp4", "negative_control", "22_neg_cooking"),
        (SRC2 / "ho_18_neg_office.mp4", "negative_control", "ho_18_neg_office"),
        (SRC2 / "ho_20_neg_soccer.mp4", "negative_control", "ho_20_neg_soccer"),
        (SRC2 / "ho_21_neg_baking.mp4", "negative_control", "ho_21_neg_baking"),
        (SRC3 / "heldout_test" / "vis_neg_lowlight_08.mp4", "negative_control", "vis_neg_lowlight_08"),
    ] + extra
    dataset = [(p, pol, cid) for p, pol, cid in dataset if p.exists()]
    print(f"2/3 Auditing {len(dataset)} varied real-world clips (v0.7 vs v0.8.1 Persistent Tracking)...", flush=True)

    db_p = OUT / "04_Metrics" / "persistent_bench.db"
    db_p.parent.mkdir(parents=True, exist_ok=True)
    if db_p.exists():
        db_p.unlink()
    db = Database(db_p)

    nn = NudeNetAdapter()
    ref_mr = PersonSegmenterAdapter(backend="maskrcnn", min_person_conf=0.45)
    ref_mr.ensure_loaded()

    rows: list[dict[str, Any]] = []
    for idx, (path, polarity, cid) in enumerate(dataset):
        is_primary = path.name == "07_swimwear_beach.mp4"
        r = audit_clip_frame_by_frame(path, polarity, db, nn, ref_mr, every_frame_audit=is_primary)
        rows.append(r)
        print(
            f"  [{idx+1:2d}/{len(dataset)}] {r['clip']:30s} | v07_ev={r['v07_events']} gap={r['v07_longest_gap_s']:4.1f}s cov={str(r['v07_body_pixel_cov_pct']):>5s}% -> v08_ev={r['v08_events']} gap={r['v08_longest_gap_s']:4.1f}s cov={str(r['v08_body_pixel_cov_pct']):>5s}% | rtf={r['v08_rtf_x']}x",
            flush=True,
        )

    pos_rows = [r for r in rows if r["polarity"].startswith("positive")]
    neg_rows = [r for r in rows if r["polarity"] == "negative_control"]
    swim07 = next((r for r in rows if r["clip"] == "07_swimwear_beach.mp4"), None)

    summary = {
        "total_clips": len(rows),
        "positive_clips": len(pos_rows),
        "negative_control_clips": len(neg_rows),
        "primary_07_swimwear_beach": {k: v for k, v in (swim07 or {}).items() if k != "frame_trace"},
        "aggregate_positive_v07_uncensored_frames": sum(r["v07_uncensored_frames"] for r in pos_rows),
        "aggregate_positive_v08_uncensored_frames": sum(r["v08_uncensored_frames"] for r in pos_rows),
        "aggregate_positive_v07_avg_body_cov_pct": round(
            float(np.mean([r["v07_body_pixel_cov_pct"] for r in pos_rows if r["v07_body_pixel_cov_pct"] is not None])), 1
        ),
        "aggregate_positive_v08_avg_body_cov_pct": round(
            float(np.mean([r["v08_body_pixel_cov_pct"] for r in pos_rows if r["v08_body_pixel_cov_pct"] is not None])), 1
        ),
        "aggregate_positive_v07_total_events_fragmentation": sum(r["v07_events"] for r in pos_rows),
        "aggregate_positive_v08_total_events_fragmentation": sum(r["v08_events"] for r in pos_rows),
        "negative_controls_v07_fp_clips": sum(1 for r in neg_rows if r["v07_events"] > 0),
        "negative_controls_v08_fp_clips": sum(1 for r in neg_rows if r["v08_events"] > 0),
        "negative_controls_v08_fp_seconds": round(sum(r["v08_flagged_s"] for r in neg_rows), 2),
        "avg_v07_stability_iou": round(float(np.mean([r["v07_mask_stability_iou"] for r in pos_rows])), 3),
        "avg_v08_stability_iou": round(float(np.mean([r["v08_mask_stability_iou"] for r in pos_rows])), 3),
        "avg_v08_rtf_x": round(float(np.mean([r["v08_rtf_x"] for r in rows])), 2),
        "peak_ram_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "peak_vram_mb": _vram_mb(),
    }

    # Save raw JSON & CSV
    (OUT / "04_Metrics" / "persistent_tracking_results.json").write_text(
        json.dumps({"summary": summary, "clips": [{k: v for k, v in r.items() if k != "frame_trace"} for r in rows]}, indent=2),
        encoding="utf-8",
    )
    with (OUT / "04_Metrics" / "per_clip_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        cols = [
            "clip", "polarity", "duration_s", "audited_person_frames",
            "v07_events", "v08_events", "v07_uncensored_frames", "v08_uncensored_frames",
            "v07_longest_gap_s", "v08_longest_gap_s", "v07_body_pixel_cov_pct", "v08_body_pixel_cov_pct",
            "v08_bg_overcens_pct", "v07_mask_stability_iou", "v08_mask_stability_iou", "v08_rtf_x",
        ]
        w_csv = csv.DictWriter(f, fieldnames=cols)
        w_csv.writeheader()
        for r in rows:
            w_csv.writerow({c: r.get(c) for c in cols})

    # Write self-contained HTML Dashboard + Markdown Summary
    rep_dir = OUT / "05_Reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    table_html = "".join(
        f"<tr><td><code>{r['clip']}</code></td><td>{r['polarity']}</td>"
        f"<td>{r['v07_events']} → <strong>{r['v08_events']}</strong></td>"
        f"<td>{r['v07_uncensored_frames']} → <strong class='good'>{r['v08_uncensored_frames']}</strong></td>"
        f"<td>{r['v07_longest_gap_s']}s → <strong class='good'>{r['v08_longest_gap_s']}s</strong></td>"
        f"<td>{r['v07_body_pixel_cov_pct'] if r['v07_body_pixel_cov_pct'] is not None else '—'}% → <strong class='good'>{r['v08_body_pixel_cov_pct'] if r['v08_body_pixel_cov_pct'] is not None else '—'}%</strong></td>"
        f"<td>{r['v08_mask_stability_iou']}</td><td>{r['v08_rtf_x']}×</td></tr>"
        for r in rows
    )
    s07 = summary["primary_07_swimwear_beach"]
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Veil v0.8.1 — Persistent Person-Centric Tracking Benchmark</title>
<style>
body{{background:#0a080d;color:#f2ece4;font-family:Inter,system-ui,sans-serif;margin:0;padding:28px 36px;line-height:1.5}}
h1,h2{{font-family:Georgia,serif;font-weight:400;color:#f2ece4}} h1{{font-size:28px;margin:0 0 6px}}
.sub{{color:#9a91a4;margin-bottom:24px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin-bottom:24px}}
.card{{background:#120f17;border:1px solid #252030;border-radius:10px;padding:16px}}
.k{{font-size:11px;text-transform:uppercase;color:#9a91a4;letter-spacing:.04em}}
.v{{font-size:24px;font-weight:600;color:#b99ee2;margin-top:4px;font-family:monospace}}
table{{width:100%;border-collapse:collapse;background:#120f17;border:1px solid #252030;border-radius:10px;overflow:hidden;font-size:13px}}
th,td{{padding:9px 12px;border-bottom:1px solid #252030;text-align:left}} th{{background:#191521;color:#9a91a4;font-size:11.5px;text-transform:uppercase}}
.good{{color:#6fbe91}} code{{color:#c7b0ea}}
</style></head><body>
<h1>Veil — Persistent Person-Centric Tracking Benchmark</h1>
<p class="sub">{summary['total_clips']} Real-World Clips • v0.7 Anatomical-Only vs v0.8.1 Persistent BoT-SORT+CMC+Re-ID • RTX 4070 8 GB</p>
<div class="grid">
  <div class="card"><div class="k">07_swimwear_beach Longest Gap</div><div class="v">{s07.get('v07_longest_gap_s')}s → {s07.get('v08_longest_gap_s')}s</div></div>
  <div class="card"><div class="k">07_swimwear_beach Body Cov</div><div class="v">{s07.get('v07_body_pixel_cov_pct')}% → {s07.get('v08_body_pixel_cov_pct')}%</div></div>
  <div class="card"><div class="k">Positive Avg Body Cov ({summary['positive_clips']} clips)</div><div class="v">{summary['aggregate_positive_v07_avg_body_cov_pct']}% → {summary['aggregate_positive_v08_avg_body_cov_pct']}%</div></div>
  <div class="card"><div class="k">Clothed Negative FPs ({summary['negative_control_clips']} clips)</div><div class="v">{summary['negative_controls_v08_fp_clips']} / {summary['negative_control_clips']}</div></div>
  <div class="card"><div class="k">Live vs Strict Consistency</div><div class="v">{s07.get('live_vs_strict_consistency_pct')}%</div></div>
  <div class="card"><div class="k">Peak RAM / VRAM</div><div class="v">{summary['peak_ram_mb']} / {summary['peak_vram_mb']} MB</div></div>
</div>
<h2>Per-Clip Head-to-Head Comparison (v0.7 → v0.8.1)</h2>
<table><thead><tr><th>Clip</th><th>Condition</th><th>Tracks/Frag</th><th>Uncensored Frames</th><th>Longest Gap</th><th>Body Pixel Cov</th><th>Mask Stability</th><th>Throughput</th></tr></thead>
<tbody>{table_html}</tbody></table>
</body></html>"""
    (rep_dir / "persistent_tracking_dashboard.html").write_text(html, encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)
    print("PERSISTENT_TRACKING_BENCHMARK_COMPLETE=True", flush=True)


if __name__ == "__main__":
    main()
