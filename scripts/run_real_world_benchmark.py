from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from veil.db import Database, utc_now
from veil.detectors.clip_context_adapter import ClipContextAdapter
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.subtitle_profanity import SubtitleProfanityDetector
from veil.detectors.whisper_profanity import WhisperProfanityDetector
from veil.export.renderer import render_filtered_export
from veil.export.strict_cache import prepare_cached_filtered_media, prepare_strict_segment
from veil.media.probe import compute_file_fingerprint, probe_media
from veil.models import (
    AnalysisMode,
    AnalysisRequest,
    MediaItem,
    PolicyAction,
    PolicyRecord,
    PolicyRule,
)
from veil.policy.manifest import compile_edit_manifest
from veil.processing.runner import run_analysis

VEIL_OUT = Path(r"D:\Downloads\VEIL")
SRC_DIR = VEIL_OUT / "01_Source_Clips"
ANN_DIR = VEIL_OUT / "02_Annotations"
FILT_DIR = VEIL_OUT / "03_Filtered_Clips"
DET_DIR = VEIL_OUT / "04_Detection_Comparisons"
AUD_DIR = VEIL_OUT / "05_Audio_Comparisons"
BENCH_DIR = VEIL_OUT / "06_Benchmarks"
REP_DIR = VEIL_OUT / "08_Reports"


def _gpu_vram_mb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1)
    except Exception:
        pass
    return None


def _gpu_peak_vram_mb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1)
    except Exception:
        pass
    return None


def main() -> None:
    manifest_file = SRC_DIR / "source_manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(f"Missing {manifest_file}")

    source_items = json.loads(manifest_file.read_text(encoding="utf-8"))
    clips = [x for x in source_items if (SRC_DIR / x["filename"]).exists()]
    print(f"Loaded {len(clips)} real-world clips from {SRC_DIR}", flush=True)

    proc_ps = psutil.Process(os.getpid())
    clip_detector = ClipContextAdapter(include_violence=False)
    clip_violence_eval = ClipContextAdapter(include_violence=True)
    nudenet = NudeNetAdapter()
    whisper_det = WhisperProfanityDetector(model_size="tiny", device="auto", compute_type="int8")

    # Warm up OpenCLIP GPU once so per-clip timings reflect steady state
    import numpy as np
    t_warm = time.perf_counter()
    clip_detector.detect_frame(np.zeros((224, 224, 3), dtype=np.uint8), 0.0, 0)
    clip_warmup_s = round(time.perf_counter() - t_warm, 2)
    print(f"OpenCLIP ready on {clip_detector.info().providers} (warmup {clip_warmup_s}s, VRAM={_gpu_vram_mb()} MB)", flush=True)

    with tempfile.TemporaryDirectory(prefix="veil_real_bench_") as tmp:
        tmp_path = Path(tmp)
        db = Database(tmp_path / "real_bench.db")

        reference_annotations: list[dict] = []
        clip_results: list[dict] = []
        audio_results: list[dict] = []

        # Per-category confusion tallies (clip-level presence evaluation on real-world YouTube clips)
        categories_eval = ["kissing", "intimacy", "revealing_clothing", "nudity_partial", "profanity"]
        tally = {c: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for c in categories_eval}
        negative_clips_total = 0
        negative_clips_false_censored = 0

        for idx, item in enumerate(clips):
            cid = item["clip_id"]
            vid_path = SRC_DIR / item["filename"]
            sub_path = (SRC_DIR / item["subtitle_filename"]) if item.get("subtitle_filename") else None
            target_cat = item["target_category"]

            t_imp = time.perf_counter()
            pr = probe_media(vid_path)
            import_ms = round((time.perf_counter() - t_imp) * 1000.0, 1)

            media = db.upsert_media(
                MediaItem(
                    id=f"real-{cid}",
                    file_path=pr.file_path,
                    filename=pr.filename,
                    fingerprint=pr.fingerprint,
                    file_size_bytes=pr.file_size_bytes,
                    duration_s=pr.duration_s,
                    width=pr.width,
                    height=pr.height,
                    fps=pr.fps,
                    video_codec=pr.video_codec,
                    audio_codec=pr.audio_codec,
                    has_audio=pr.has_audio,
                    audio_stream_count=pr.audio_stream_count,
                    audio_sample_rate=pr.audio_sample_rate,
                    audio_channels=pr.audio_channels,
                    browser_compatible=pr.browser_compatible,
                    embedded_subtitle_count=len(pr.embedded_subtitles),
                    subtitle_path=str(sub_path) if (sub_path and sub_path.exists()) else None,
                    scene_boundaries=[],
                    created_at=utc_now(),
                )
            )

            # Run NudeNet + OpenCLIP Context (Thorough 2 fps full decode) + Subtitle Profanity
            det_ids = ["nudenet_320n", "clip_context_vitb32"]
            if media.subtitle_path:
                det_ids.append("subtitle_profanity")

            stages: dict = {}
            t_scan = time.perf_counter()
            runs, events = run_analysis(
                db,
                media,
                AnalysisRequest(
                    detector_ids=det_ids,
                    analysis_mode=AnalysisMode.THOROUGH,
                    min_confidence=0.45,
                    uncertain_min_confidence=0.38,
                    pad_s=0.15,
                ),
                stage_timings=stages,
            )
            scan_s = round(time.perf_counter() - t_scan, 2)

            # For profanity clips (and 2 negative controls), also run Faster-Whisper ASR
            asr_events = []
            asr_ms = 0.0
            if target_cat == "profanity" or cid in ("20_neg_conversation", "10_medical_cpr"):
                t_asr = time.perf_counter()
                try:
                    srt_out = AUD_DIR / f"{cid}_whisper.srt"
                    asr_evs, _ = whisper_det.detect_media(
                        vid_path, media.id, f"asr-{cid}", transcript_srt_out=srt_out
                    )
                    asr_events = asr_evs
                    events.extend(asr_evs)
                except Exception as ex:
                    print(f"[ASR ERR] {cid}: {ex}", flush=True)
                asr_ms = round((time.perf_counter() - t_asr) * 1000.0, 1)

            detected_cats = sorted({e.category for e in events})
            is_negative = target_cat in ("negative_control", "medical_control")

            if is_negative:
                negative_clips_total += 1
                # Count as false censorship if any non-ignored category fired with confidence >= 0.45
                strong_fp = [e for e in events if e.confidence >= 0.45 and e.category in categories_eval]
                if strong_fp:
                    negative_clips_false_censored += 1

            for cat in categories_eval:
                expected_here = (target_cat == cat)
                predicted_here = cat in detected_cats
                if expected_here and predicted_here:
                    tally[cat]["tp"] += 1
                elif expected_here and not predicted_here:
                    tally[cat]["fn"] += 1
                elif not expected_here and predicted_here:
                    # Only count as FP on negative controls or unrelated categories (kissing & intimacy naturally co-occur)
                    if not ({target_cat, cat} <= {"kissing", "intimacy"}) and not ({target_cat, cat} <= {"revealing_clothing", "nudity_partial"}):
                        tally[cat]["fp"] += 1
                    else:
                        tally[cat]["tn"] += 1
                else:
                    tally[cat]["tn"] += 1

            # Build reference annotation record (honestly distinguishing verified clip-level ground truth vs model pseudo-intervals)
            reference_annotations.append({
                "clip_id": cid,
                "filename": item["filename"],
                "url": item["url"],
                "duration_s": round(pr.duration_s, 2),
                "verified_clip_label": {
                    "target_category": target_cat,
                    "is_negative_control": is_negative,
                    "expected_action": item["expected_action"],
                    "annotation_confidence": "verified_clip_level",
                },
                "pseudo_labeled_intervals": [
                    {
                        "category": e.category,
                        "start_s": e.start_s,
                        "end_s": e.end_s,
                        "confidence": e.confidence,
                        "source_model": e.source_model,
                        "uncertain": e.uncertain,
                        "annotation_type": "auto_pseudo_label",
                    }
                    for e in events
                ],
            })

            clip_results.append({
                "clip_id": cid,
                "target_category": target_cat,
                "duration_s": round(pr.duration_s, 2),
                "import_ms": import_ms,
                "scan_s": scan_s,
                "realtime_factor": round(pr.duration_s / max(0.01, scan_s), 1),
                "detected_categories": detected_cats,
                "event_count": len(events),
                "asr_ms": asr_ms,
                "asr_profanity_events": len(asr_events),
                "events_summary": [
                    {
                        "category": e.category,
                        "start_s": e.start_s,
                        "end_s": e.end_s,
                        "confidence": e.confidence,
                        "source": e.source_model,
                    }
                    for e in events[:12]
                ],
            })

            if target_cat == "profanity" or asr_events:
                audio_results.append({
                    "clip_id": cid,
                    "target_category": target_cat,
                    "has_subtitles": bool(media.subtitle_path),
                    "asr_ms": asr_ms,
                    "subtitle_events": len([e for e in events if e.source_model == "subtitle_profanity"]),
                    "whisper_events": len(asr_events),
                    "matched_words": sorted({
                        w
                        for e in events
                        if e.category == "profanity"
                        for w in (e.metadata.get("matched_terms") or [])
                    }),
                })

            print(
                f"[{idx+1:02d}/{len(clips):02d}] {cid:28s} | target={target_cat:18s} | det={detected_cats} ({len(events)} evs, {scan_s}s)",
                flush=True,
            )

        # --- Mode comparison on 3 representative clips (kissing, swimwear, negative control) ---
        mode_bench_clips = [c for c in clips if c["clip_id"] in ("01_kissing_wedding", "06_swimwear_fashion", "19_neg_landscape")]
        mode_comparison = []
        for mode in (AnalysisMode.FAST, AnalysisMode.BALANCED, AnalysisMode.THOROUGH, AnalysisMode.HIGH_FREQUENCY):
            total_dur = 0.0
            total_scan = 0.0
            total_frames = 0
            total_evs = 0
            for c in mode_bench_clips:
                m = db.get_media(f"real-{c['clip_id']}")
                if not m:
                    continue
                t0 = time.perf_counter()
                m_runs, m_evs = run_analysis(
                    db,
                    m,
                    AnalysisRequest(
                        detector_ids=["nudenet_320n", "clip_context_vitb32"],
                        analysis_mode=mode,
                        min_confidence=0.38,
                        force_rerun=True,
                    ),
                )
                dt = time.perf_counter() - t0
                total_dur += m.duration_s
                total_scan += dt
                total_frames += sum(r.frame_count for r in m_runs)
                total_evs += len(m_evs)

            mode_comparison.append({
                "mode": mode.value,
                "clips_tested": len(mode_bench_clips),
                "total_video_s": round(total_dur, 2),
                "total_scan_s": round(total_scan, 2),
                "realtime_factor": round(total_dur / max(0.01, total_scan), 1),
                "total_inferred_frames": total_frames,
                "actual_inference_fps": round(total_frames / max(0.01, total_dur), 2),
                "events_emitted": total_evs,
            })

        # --- Generate real filtered exports + strict segmented startup timing ---
        exports_summary = []
        export_targets = [
            ("01_kissing_wedding", "kissing", PolicyAction.SKIP_INTERVAL, "01_kissing_skipped.mp4"),
            ("04_intimacy_dance", "intimacy", PolicyAction.OBSCURE_FRAME, "04_intimacy_obscured.mp4"),
            ("06_swimwear_fashion", "revealing_clothing", PolicyAction.OBSCURE_FRAME, "06_swimwear_blurred.mp4"),
            ("09_torso_boxing", "nudity_partial", PolicyAction.COVER_REGION, "09_torso_opaque_cover.mp4"),
            ("11_profanity_clear_kitchen", "profanity", PolicyAction.BLEEP_AUDIO, "11_profanity_bleeped.mp4"),
            ("12_profanity_clear_comedy", "profanity", PolicyAction.MUTE_AUDIO, "12_profanity_muted.mp4"),
        ]
        strict_seg0_time_s = None
        for cid, cat, act, out_name in export_targets:
            m = db.get_media(f"real-{cid}")
            if not m:
                continue
            evs = db.list_events(m.id)
            pol = PolicyRecord(
                id=f"pol-{cid}",
                name=f"Export {cat} -> {act.value}",
                rules={
                    cat: PolicyRule(category=cat, action=act, uncertain_action=act, min_confidence=0.35, padding_s=0.15)
                },
                updated_at=utc_now(),
            )
            man = compile_edit_manifest(m, evs, pol, runs=db.list_runs_for_media(m.id))
            if not man.keep_segments:
                continue
            orig_fp = compute_file_fingerprint(Path(m.file_path))
            res = render_filtered_export(m, man, output_dir=FILT_DIR, output_filename=out_name)
            assert compute_file_fingerprint(Path(m.file_path)) == orig_fp
            exports_summary.append({
                "clip_id": cid,
                "category": cat,
                "action": act.value,
                "output_file": out_name,
                "render_time_s": res.render_time_s,
                "expected_duration_s": res.expected_duration_s,
                "actual_duration_s": res.actual_video_duration_s,
                "av_sync_drift_ms": res.av_sync_drift_ms,
                "source_unchanged": True,
            })
            if strict_seg0_time_s is None:
                t_seg = time.perf_counter()
                seg_info = prepare_strict_segment(m, man, segment_index=0, segment_duration_s=15.0)
                strict_seg0_time_s = round(time.perf_counter() - t_seg, 3)

        # Compute per-category P/R/F1
        per_cat_metrics = {}
        for cat, c in tally.items():
            tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
            prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            per_cat_metrics[cat] = {
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }

        # Write all deliverable JSON reports
        (ANN_DIR / "reference_annotations.json").write_text(
            json.dumps(reference_annotations, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (DET_DIR / "clip_by_clip_detections.json").write_text(
            json.dumps(clip_results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (DET_DIR / "per_category_metrics.json").write_text(
            json.dumps({
                "dataset_clips": len(clips),
                "negative_controls_total": negative_clips_total,
                "negative_controls_false_censored": negative_clips_false_censored,
                "negative_false_censorship_rate": round(negative_clips_false_censored / max(1, negative_clips_total), 4),
                "per_category_clip_level": per_cat_metrics,
                "explicit_nudity_status": "unmeasured_on_youtube_lawful_scope",
            }, indent=2),
            encoding="utf-8",
        )
        (DET_DIR / "mode_comparison.json").write_text(
            json.dumps(mode_comparison, indent=2), encoding="utf-8"
        )
        (AUD_DIR / "audio_censorship_report.json").write_text(
            json.dumps(audio_results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (BENCH_DIR / "system_and_throughput_benchmarks.json").write_text(
            json.dumps({
                "clip_provider": clip_detector.info().providers,
                "clip_warmup_s": clip_warmup_s,
                "process_ram_mb": round(proc_ps.memory_info().rss / (1024 ** 2), 1),
                "gpu_vram_allocated_mb": _gpu_vram_mb(),
                "gpu_vram_peak_mb": _gpu_peak_vram_mb(),
                "time_to_first_strict_segment_s": strict_seg0_time_s,
                "mode_comparison": mode_comparison,
                "filtered_exports": exports_summary,
            }, indent=2),
            encoding="utf-8",
        )

        print("\n=== REAL-WORLD BENCHMARK SUMMARY ===", flush=True)
        print(json.dumps({
            "clips_evaluated": len(clips),
            "per_category": per_cat_metrics,
            "negative_false_censorship": f"{negative_clips_false_censored}/{negative_clips_total}",
            "time_to_first_strict_segment_s": strict_seg0_time_s,
            "exports_created": len(exports_summary),
            "ram_mb": round(proc_ps.memory_info().rss / (1024 ** 2), 1),
            "gpu_peak_vram_mb": _gpu_peak_vram_mb(),
        }, indent=2), flush=True)


if __name__ == "__main__":
    main()
