from __future__ import annotations

import json
import os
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
from veil.detectors.whisper_profanity import WhisperProfanityDetector
from veil.media.probe import probe_media
from veil.models import AnalysisMode, AnalysisRequest, MediaItem
from veil.processing.runner import run_analysis

VAL_ROOT = Path(r"D:\Downloads\VEIL\09_Independent_Validation")
CLIP_DIR = VAL_ROOT / "01_HeldOut_Clips"
ANN_DIR = VAL_ROOT / "02_Annotations"
RES_DIR = VAL_ROOT / "03_Detection_Results"


def _gpu_peak_vram_mb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 1)
    except Exception:
        pass
    return None


def main() -> None:
    manifest_file = CLIP_DIR / "heldout_manifest.json"
    items = json.loads(manifest_file.read_text(encoding="utf-8"))
    clips = [x for x in items if (CLIP_DIR / x["filename"]).exists()]
    print(f"Running FROZEN v0.5.0 independent validation on {len(clips)} held-out clips...", flush=True)

    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    whisper_det = WhisperProfanityDetector(model_size="tiny", device="auto", compute_type="int8")

    # Warm up OpenCLIP
    import numpy as np
    clip_det = ClipContextAdapter()
    clip_det.detect_frame(np.zeros((224, 224, 3), dtype=np.uint8), 0.0, 0)

    categories_eval = ["kissing", "intimacy", "revealing_clothing", "nudity_partial", "profanity"]
    # Track both clip-level presence and event-level totals
    clip_tally = {c: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for c in categories_eval}
    event_counts = {c: {"tp_events": 0, "fp_events": 0, "total_duration_s": 0.0} for c in categories_eval}

    neg_total = 0
    neg_false_censored_default = 0  # under Default Safe Policy (where revealing_clothing=ignore, nudity_partial=manual_review)
    neg_false_censored_any = 0      # if every category were enabled

    annotations_out = []
    clip_results = []
    failures = []

    with tempfile.TemporaryDirectory(prefix="veil_heldout_") as tmp:
        db = Database(Path(tmp) / "heldout.db")

        for idx, item in enumerate(clips):
            cid = item["clip_id"]
            vid_path = CLIP_DIR / item["filename"]
            sub_path = (CLIP_DIR / item["subtitle_filename"]) if item.get("subtitle_filename") else None
            target_cat = item["target_category"]
            is_negative = target_cat in ("negative_control", "medical_control")

            pr = probe_media(vid_path)
            media = db.upsert_media(
                MediaItem(
                    id=f"ho-{cid}",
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

            det_ids = ["nudenet_320n", "clip_context_vitb32"]
            if media.subtitle_path:
                det_ids.append("subtitle_profanity")

            t0 = time.perf_counter()
            runs, events = run_analysis(
                db,
                media,
                AnalysisRequest(
                    detector_ids=det_ids,
                    analysis_mode=AnalysisMode.THOROUGH,
                    # Exact frozen v0.5.0 defaults (min_confidence=0.45, uncertain_min_confidence=0.35)
                ),
            )
            scan_s = round(time.perf_counter() - t0, 2)

            asr_events = []
            if target_cat == "profanity" or cid in ("ho_18_neg_office", "ho_17_neg_medical"):
                try:
                    asr_evs, _ = whisper_det.detect_media(vid_path, media.id, f"asr-{cid}")
                    asr_events = asr_evs
                    events.extend(asr_evs)
                except Exception as ex:
                    print(f"[ASR ERR] {cid}: {ex}", flush=True)

            # Filter to events meeting policy min_confidence (>= 0.45) for active censorship evaluation
            active_events = [e for e in events if e.confidence >= 0.45]
            detected_cats = sorted({e.category for e in active_events})

            if is_negative:
                neg_total += 1
                if any(e.category in ("nudity_explicit", "kissing", "intimacy", "profanity") for e in active_events):
                    neg_false_censored_default += 1
                if any(e.category in categories_eval or e.category == "nudity_explicit" for e in active_events):
                    neg_false_censored_any += 1

            for cat in categories_eval:
                expected_here = target_cat == cat
                cat_evs = [e for e in active_events if e.category == cat]
                predicted_here = len(cat_evs) > 0
                ev_dur = round(sum(e.end_s - e.start_s for e in cat_evs), 2)
                event_counts[cat]["total_duration_s"] = round(event_counts[cat]["total_duration_s"] + ev_dur, 2)

                if expected_here and predicted_here:
                    clip_tally[cat]["tp"] += 1
                    event_counts[cat]["tp_events"] += len(cat_evs)
                elif expected_here and not predicted_here:
                    clip_tally[cat]["fn"] += 1
                    failures.append({
                        "type": "false_negative",
                        "clip_id": cid,
                        "expected_category": cat,
                        "detected_categories": detected_cats,
                        "title": item.get("title"),
                    })
                elif not expected_here and predicted_here:
                    if not ({target_cat, cat} <= {"kissing", "intimacy"}) and not ({target_cat, cat} <= {"revealing_clothing", "nudity_partial"}):
                        clip_tally[cat]["fp"] += 1
                        event_counts[cat]["fp_events"] += len(cat_evs)
                        failures.append({
                            "type": "false_positive",
                            "clip_id": cid,
                            "target_category": target_cat,
                            "spurious_category": cat,
                            "spurious_event_count": len(cat_evs),
                            "spurious_duration_s": ev_dur,
                            "title": item.get("title"),
                        })
                    else:
                        clip_tally[cat]["tn"] += 1
                else:
                    clip_tally[cat]["tn"] += 1

            annotations_out.append({
                "clip_id": cid,
                "filename": item["filename"],
                "url": item["url"],
                "duration_s": round(pr.duration_s, 2),
                "verified_annotation": {
                    "target_category": target_cat,
                    "is_negative_control": is_negative,
                    "expected_action": item["expected_action"],
                    "source": "verified_heldout_clip_label",
                },
                "model_pseudo_labels": [
                    {
                        "category": e.category,
                        "start_s": e.start_s,
                        "end_s": e.end_s,
                        "confidence": e.confidence,
                        "source_model": e.source_model,
                        "uncertain": e.uncertain,
                        "source": "frozen_v050_pseudo_label",
                    }
                    for e in active_events
                ],
            })

            clip_results.append({
                "clip_id": cid,
                "target_category": target_cat,
                "duration_s": round(pr.duration_s, 2),
                "scan_s": scan_s,
                "realtime_factor": round(pr.duration_s / max(0.01, scan_s), 1),
                "detected_categories": detected_cats,
                "active_event_count": len(active_events),
                "all_event_count": len(events),
                "asr_events": len(asr_events),
            })

            print(
                f"[{idx+1:02d}/{len(clips):02d}] {cid:26s} | target={target_cat:18s} | det={detected_cats} ({len(active_events)} active, {scan_s}s)",
                flush=True,
            )

    metrics = {}
    for cat, t in clip_tally.items():
        tp, fp, fn, tn = t["tp"], t["fp"], t["fn"], t["tn"]
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        ev_tp = event_counts[cat]["tp_events"]
        ev_fp = event_counts[cat]["fp_events"]
        ev_prec = ev_tp / float(ev_tp + ev_fp) if (ev_tp + ev_fp) > 0 else 0.0
        metrics[cat] = {
            "sample_counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "support_pos": tp + fn},
            "clip_precision": round(prec, 4),
            "clip_recall": round(rec, 4),
            "clip_f1": round(f1, 4),
            "event_level": {
                "tp_events": ev_tp,
                "fp_events": ev_fp,
                "event_precision": round(ev_prec, 4),
                "total_flagged_duration_s": event_counts[cat]["total_duration_s"],
            },
        }

    summary = {
        "evaluation_protocol": "FROZEN v0.5.0 (047ae83) on unseen held-out YouTube clips — zero tuning on held-out set",
        "clips_evaluated": len(clips),
        "per_category": metrics,
        "negative_controls": {
            "total": neg_total,
            "false_censored_under_default_policy": neg_false_censored_default,
            "false_censored_if_all_experimental_enabled": neg_false_censored_any,
            "default_policy_false_censorship_rate": round(neg_false_censored_default / max(1, neg_total), 4),
        },
        "explicit_nudity_status": "unmeasured_on_public_youtube_scope",
        "system_telemetry": {
            "cpu_pct": proc.cpu_percent(interval=None),
            "ram_mb": round(proc.memory_info().rss / (1024 ** 2), 1),
            "gpu_peak_vram_mb": _gpu_peak_vram_mb(),
        },
        "failure_cases_count": len(failures),
    }

    (ANN_DIR / "heldout_annotations.json").write_text(json.dumps(annotations_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (RES_DIR / "heldout_clip_results.json").write_text(json.dumps(clip_results, indent=2, ensure_ascii=False), encoding="utf-8")
    (RES_DIR / "heldout_failures.json").write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")
    (RES_DIR / "heldout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== INDEPENDENT HELD-OUT VALIDATION SUMMARY (FROZEN v0.5.0) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
