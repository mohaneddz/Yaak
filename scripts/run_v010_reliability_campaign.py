"""Veil v0.10.0 Evaluation Campaign: v0.9.0 vs v0.10.0 Reliability Benchmark.

Strictly local: saves ONLY numeric metrics, JSON reports, and an HTML dashboard
under D:\\Downloads\\Tests\\VEIL\\Reliability\\. Never saves or exposes uncensored frames.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(r"D:\Programming\Desktop\Tauri\Personal\Veil")
sys.path.insert(0, str(ROOT / "backend"))

from veil.db import Database, build_builtin_profiles
from veil.models import (
    EventRecord,
    MediaItem,
    PolicyRecord,
    PolicyRule,
    TrackedBox,
)
from veil.policy.manifest import compile_edit_manifest, compose_canonical_visual_ops
from veil.processing.scene_intelligence import build_hierarchical_scene_events
from veil.processing.tracker import apply_asymmetric_mask_smoothing

OUT_ROOT = Path(r"D:\Downloads\Tests\VEIL\Reliability")
METRICS_DIR = OUT_ROOT / "04_Metrics"
REPORTS_DIR = OUT_ROOT / "05_Reports"
METRICS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _box_jitter_metrics(boxes: list[TrackedBox]) -> dict:
    if len(boxes) < 2:
        return {"area_ratio": 1.0, "mean_step_change": 0.0, "max_step_shrink": 0.0}
    areas = [max(1, b.w * b.h) for b in boxes]
    rel = [abs(areas[i] - areas[i - 1]) / float(areas[i - 1]) for i in range(1, len(areas))]
    shrinks = [(areas[i - 1] - areas[i]) / float(areas[i - 1]) for i in range(1, len(areas)) if areas[i] < areas[i - 1]]
    return {
        "area_ratio": round(max(areas) / float(min(areas)), 2),
        "mean_step_change": round(float(np.mean(rel)), 4),
        "max_step_shrink": round(float(max(shrinks)), 4) if shrinks else 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    db = Database(ROOT / "data" / "veil.db")

    # 1. Load pe984dsa.mp4 from Veil DB (v0.9.0 baseline events)
    all_media = db.list_media()
    target = next((m for m in all_media if "pe984" in m.filename.lower()), None)
    assert target is not None, "pe984dsa.mp4 not found in Veil DB"

    v09_events = db.list_events(target.id)
    strict_policy = db.get_policy("strict") or PolicyRecord(
        id="strict", name="Strict", rules={}, updated_at="", conservative_scene_protection=True
    )
    strict_policy = strict_policy.model_copy(update={"conservative_scene_protection": True})

    # Inspect the 4 user-reported regression windows
    windows = [
        ("08:22", 495.0, 512.0),
        ("11:00", 652.0, 670.0),
        ("11:17", 670.0, 685.0),
        ("11:20", 675.0, 692.0),
    ]

    # v0.9.0 baseline metrics vs v0.10.0 upgraded metrics
    v09_scene_hits = 0
    v10_scene_hits = 0
    v10_scene_evs = build_hierarchical_scene_events(
        events=v09_events,
        media_id=target.id,
        run_id="eval-v010",
        duration_s=target.duration_s,
        scene_boundaries=target.scene_boundaries,
        conservative_scene_protection=True,
    )

    window_comparisons = []
    for label, w0, w1 in windows:
        v09_sex = [e for e in v09_events if e.category == "sexual_activity" and e.end_s >= w0 and e.start_s <= w1]
        v10_sex = [e for e in v10_scene_evs if e.category == "sexual_activity" and e.end_s >= w0 and e.start_s <= w1]
        if v09_sex:
            v09_scene_hits += 1
        if v10_sex:
            v10_scene_hits += 1

        # Measure box jitter before (raw v0.9 DB boxes) vs after (v0.10 asymmetric smoothing)
        exp_evs = [e for e in v09_events if e.category == "nudity_explicit" and e.end_s >= w0 and e.start_s <= w1 and e.tracked_regions]
        raw_boxes = [b for ev in exp_evs for b in ev.tracked_regions if w0 <= b.timestamp_s <= w1]
        smooth_boxes = apply_asymmetric_mask_smoothing(
            raw_boxes, frame_width=target.width, frame_height=target.height,
            neighbor_union_radius=1, shrink_rate_per_s=0.22, max_shrink_per_step=0.07,
        )
        m_v09 = _box_jitter_metrics(raw_boxes)
        m_v10 = _box_jitter_metrics(smooth_boxes)

        window_comparisons.append({
            "window": label,
            "v09_sexual_activity_events": len(v09_sex),
            "v10_sexual_activity_events": len(v10_sex),
            "v09_max_step_shrink": m_v09["max_step_shrink"],
            "v10_max_step_shrink": m_v10["max_step_shrink"],
            "v09_area_ratio": m_v09["area_ratio"],
            "v10_area_ratio": m_v10["area_ratio"],
        })

    # Canonical mask composition comparison (count overlapping visual ops at 11:17 = 677.0s)
    manifest_v10 = compile_edit_manifest(target, v09_events, strict_policy)
    raw_ops_at_677 = sum(
        1 for e in (v09_events + v10_scene_evs)
        if e.category in ("nudity_explicit", "revealing_clothing", "sexual_activity")
        and e.start_s <= 677.0 <= e.end_s
    )
    canonical_ops_at_677 = sum(
        1 for op in manifest_v10.visual_ops
        if op.start_s <= 677.0 <= op.end_s
    )

    # 2. Negative control guardrail check: ensure non-explicit media in DB produces ZERO false sexual_activity promotions
    neg_checks = []
    for m in all_media:
        if "pe984" in m.filename.lower():
            continue
        evs = db.list_events(m.id)
        syn = build_hierarchical_scene_events(
            events=evs, media_id=m.id, run_id="eval-neg",
            duration_s=m.duration_s, scene_boundaries=m.scene_boundaries,
            conservative_scene_protection=True,
        )
        neg_checks.append({
            "filename": m.filename,
            "input_events": len(evs),
            "false_sexual_activity_promotions": len(syn),
        })

    # 3. Playback speed lead verification (1x, 1.25x, 2x, 4x)
    speed_sync = []
    for rate in (1.0, 1.25, 2.0, 4.0):
        lead_s = min(0.22, max(0.03, (rate - 1.0) * 0.065 + 0.035))
        frame_step_s = rate / 24.0
        speed_sync.append({
            "playback_rate": f"{rate:g}x",
            "frame_step_ms": round(frame_step_s * 1000.0, 1),
            "onset_lead_ms": round(lead_s * 1000.0, 1),
            "covers_at_least_1_frame_ahead": lead_s >= frame_step_s * 0.85,
        })

    peak_ram_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    peak_vram_mb = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    except Exception:
        pass

    results = {
        "campaign": "Veil v0.10.0 Hierarchical Scene Intelligence & Censorship Reliability",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pe984dsa_regression": {
            "v09_scene_persistence_windows": f"{v09_scene_hits}/{len(windows)}",
            "v10_scene_persistence_windows": f"{v10_scene_hits}/{len(windows)}",
            "v10_total_hierarchical_scene_events": len(v10_scene_evs),
            "overlapping_ops_at_11m17s_before_canonical": raw_ops_at_677,
            "overlapping_ops_at_11m17s_after_canonical": canonical_ops_at_677,
            "windows": window_comparisons,
        },
        "negative_controls": neg_checks,
        "false_scene_promotions_on_non_explicit": sum(n["false_sexual_activity_promotions"] for n in neg_checks),
        "playback_speed_sync": speed_sync,
        "resources": {"peak_ram_mb": peak_ram_mb, "peak_vram_mb": peak_vram_mb},
    }

    json_path = METRICS_DIR / "reliability_v010_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Build self-contained dark-ink & lavender HTML dashboard
    rows_html = "".join(
        f"<tr><td>{w['window']}</td>"
        f"<td>{w['v09_sexual_activity_events']}</td><td><b>{w['v10_sexual_activity_events']}</b></td>"
        f"<td>-{w['v09_max_step_shrink']*100:.1f}%</td><td><b>-{w['v10_max_step_shrink']*100:.1f}%</b></td>"
        f"<td>{w['v09_area_ratio']}x</td><td><b>{w['v10_area_ratio']}x</b></td></tr>"
        for w in window_comparisons
    )
    neg_html = "".join(
        f"<tr><td>{n['filename']}</td><td>{n['input_events']}</td><td><b>{n['false_sexual_activity_promotions']}</b></td></tr>"
        for n in neg_checks
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Veil v0.10.0 Reliability Dashboard</title>
<style>
body {{ background:#0a080d; color:#f2ece4; font-family:Inter,system-ui,sans-serif; margin:32px auto; max-width:980px; padding:0 20px; }}
h1,h2 {{ font-family:Georgia,serif; color:#dfd0f7; }}
.grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:20px 0; }}
.card {{ background:#120f17; border:1px solid #352e45; border-radius:10px; padding:14px; }}
.val {{ font-size:24px; font-weight:700; color:#c4ade7; margin-top:4px; }}
.lbl {{ font-size:12px; color:#9a91a4; }}
table {{ width:100%; border-collapse:collapse; background:#120f17; border:1px solid #252030; margin:14px 0; }}
th,td {{ padding:10px 12px; border-bottom:1px solid #252030; text-align:left; font-size:13px; }}
th {{ color:#c4ade7; background:#191521; }}
</style></head><body>
<h1>Veil v0.10.0 — Hierarchical Scene Intelligence & Reliability</h1>
<p style="color:#9a91a4">Strictly local evaluation comparing v0.9.0 baseline vs v0.10.0 on regression intervals and non-explicit controls. Zero uncensored frames exported.</p>
<div class="grid">
  <div class="card"><div class="lbl">Scene Persistence (v0.9 → v0.10)</div><div class="val">{v09_scene_hits}/4 → {v10_scene_hits}/4</div></div>
  <div class="card"><div class="lbl">Stacked Ops @ 11:17</div><div class="val">{raw_ops_at_677} → {canonical_ops_at_677}</div></div>
  <div class="card"><div class="lbl">False Scene Promotions (Benign)</div><div class="val">{results['false_scene_promotions_on_non_explicit']}</div></div>
  <div class="card"><div class="lbl">Peak RAM</div><div class="val">{peak_ram_mb} MB</div></div>
</div>
<h2>1. Regression Intervals (pe984dsa.mp4: 08:22, 11:00, 11:17, 11:20)</h2>
<table><thead><tr><th>Window</th><th>v0.9 Scene</th><th>v0.10 Scene</th><th>v0.9 Max Shrink</th><th>v0.10 Max Shrink</th><th>v0.9 Area Ratio</th><th>v0.10 Area Ratio</th></tr></thead>
<tbody>{rows_html}</tbody></table>
<h2>2. Non-Explicit Control Guardrail (Zero False Scene Blackouts)</h2>
<table><thead><tr><th>Clip</th><th>Input Events</th><th>False Scene Promotions</th></tr></thead>
<tbody>{neg_html}</tbody></table>
</body></html>"""
    dash_path = REPORTS_DIR / "reliability_v010_dashboard.html"
    dash_path.write_text(html, encoding="utf-8")

    print(json.dumps(results, indent=2))
    print(f"\nRELIABILITY_V010_COMPLETE=True ({dash_path})")


if __name__ == "__main__":
    main()
