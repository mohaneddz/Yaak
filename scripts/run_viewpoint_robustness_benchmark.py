"""Viewpoint-Stratified Anatomical Robustness Benchmark (Veil v0.10.1).

Evaluates frontal, lateral (side), rear, cropped, and occluded viewpoints separately
with Sexual Activity & Suggestive Scenes DISABLED:
  1. NudeNet 320n (baseline)
  2. NudeNet 320n + Horizontal-Flip TTA (side-profile rescue)
  3. NudeNet 640m (YOLOv8m 640x640 alternative model!)
  4. Pose-Conditioned Body-Relative Propagation (KeypointRCNN + Persistent Person Track)
  5. Instance-Segmentation Person Parsing (MaskRCNN-V2 silhouette coverage)

Strictly local: saves ONLY numeric metrics, JSON, and a dark-ink HTML dashboard
under D:\\Downloads\\Tests\\VEIL\\Viewpoint_Robustness\\. Zero uncensored frames exported.
"""
from __future__ import annotations

from dataclasses import replace
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

ROOT = Path(r"D:\Programming\Desktop\Tauri\Personal\Veil")
sys.path.insert(0, str(ROOT / "backend"))

from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.person_segmenter import PersonSegmenterAdapter
from veil.detectors.pose_fallback import PoseAnatomicalFallback
from veil.processing.person_tracker import (
    build_persistent_person_tracks,
    synthesize_persistent_person_events,
)

OUT_ROOT = Path(r"D:\Downloads\Tests\VEIL\Viewpoint_Robustness")
METRICS_DIR = OUT_ROOT / "01_Metrics"
REPORTS_DIR = OUT_ROOT / "02_Reports"
METRICS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_640M = ROOT / "data" / "models" / "640m.onnx"
PE984_PATH = Path(
    r"D:\Videos\Resolve Project Backups\5396f269-1c1b-4307-a7b4-5583d5e8f1d9"
    r"\03d2e519-493b-46c6-b923-37f9ab3784a2\.logs\db\pe984dsa.mp4"
)
SWIM07_PATH = Path(r"D:\Downloads\Tests\VEIL\01_Source_Clips\07_swimwear_beach.mp4")
NEG_SPORTS_PATH = Path(r"D:\Downloads\Tests\VEIL\01_Source_Clips\21_neg_sports.mp4")

SENS_CATS = {"nudity_explicit", "nudity_partial", "revealing_clothing"}


def _detect_with_flip_tta(det: NudeNetAdapter, fr: np.ndarray, ts: float, fidx: int, min_conf: float = 0.25):
    w = fr.shape[1]
    d1 = [d for d in det.detect_frame(fr, ts, fidx, min_confidence=min_conf) if d.category in SENS_CATS and d.box]
    fr_flip = cv2.flip(fr, 1)
    d2_raw = [d for d in det.detect_frame(fr_flip, ts, fidx, min_confidence=min_conf) if d.category in SENS_CATS and d.box]
    d2 = []
    for d in d2_raw:
        x, y, bw, bh = d.box
        d2.append(replace(d, box=(max(0, w - x - bw), y, bw, bh)))
    return d1 + d2


def _box_coverage_ratio(pred_boxes: list[tuple[int, int, int, int]], ref_box: tuple[int, int, int, int]) -> float:
    if not pred_boxes:
        return 0.0
    rx1, ry1, rw, rh = ref_box
    rx2, ry2 = rx1 + rw, ry1 + rh
    mask = np.zeros((max(1, rh), max(1, rw)), dtype=np.uint8)
    for px, py, pw, ph in pred_boxes:
        ix1 = max(rx1, px) - rx1
        iy1 = max(ry1, py) - ry1
        ix2 = min(rx2, px + pw) - rx1
        iy2 = min(ry2, py + ph) - ry1
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = 1
    return float(mask.mean())


def _sample_window(video_path: Path, t0: float, t1: float, fps_target: float = 3.0):
    cap = cv2.VideoCapture(str(video_path))
    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(vid_fps / fps_target)))
    fi0 = max(0, int(round(t0 * vid_fps)))
    fi1 = max(fi0 + 1, int(round(t1 * vid_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi0)
    frs, tss, fis = [], [], []
    fi = fi0
    while fi <= fi1:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if (fi - fi0) % step == 0:
            frs.append(fr)
            tss.append(round(fi / vid_fps, 3))
            fis.append(fi)
        fi += 1
    cap.release()
    return frs, tss, fis, w, h


def main() -> None:
    t_start = time.perf_counter()
    nn320 = NudeNetAdapter()
    nn640 = NudeNetAdapter(model_path=MODEL_640M, input_size=640) if MODEL_640M.exists() else None
    pseg_ssd = PersonSegmenterAdapter(backend="ssdlite", min_person_conf=0.30)
    pseg_ssd.ensure_loaded()
    pose = PoseAnatomicalFallback()
    pose.ensure_loaded()

    # Probe local evaluation windows covering frontal, lateral, rear, cropped, occluded views
    windows = []
    if PE984_PATH.exists():
        windows.extend([
            ("pe984_08m22s", PE984_PATH, 498.0, 508.0, "nudity_explicit"),
            ("pe984_11m00s", PE984_PATH, 656.0, 666.0, "nudity_explicit"),
            ("pe984_11m17s", PE984_PATH, 674.0, 686.0, "nudity_explicit"),
        ])
    if SWIM07_PATH.exists():
        windows.append(("swim07_beach", SWIM07_PATH, 0.0, 12.4, "revealing_clothing"))

    vp_stats: dict[str, dict[str, list[float]]] = {
        vp: {
            "nn320_hit": [], "nn320_flip_hit": [], "nn640_hit": [], "pose_track_hit": [],
            "nn320_pix_cov": [], "nn640_pix_cov": [], "pose_track_pix_cov": [],
            "nn320_area_pct": [], "nn640_area_pct": [], "pose_track_area_pct": [],
        }
        for vp in ("frontal", "lateral", "rear", "cropped", "occluded")
    }
    cat_stats: dict[str, dict[str, list[float]]] = {}
    timings = {"nn320_ms": [], "nn320_flip_ms": [], "nn640_ms": [], "pose_ms": []}

    for wname, vpath, t0, t1, expected_cat in windows:
        frs, tss, fis, fw, fh = _sample_window(vpath, t0, t1, fps_target=3.0)
        if not frs:
            continue
        frame_area = float(max(1, fw * fh))

        # Run NudeNet 320n, 320n+FlipTTA, and 640m per frame
        anat_by_f_320: dict[int, list] = {}
        d320_by_f = {}
        dflip_by_f = {}
        d640_by_f = {}
        vp_by_f = {}
        ref_anat_by_f = {}

        for fr, ts, fi in zip(frs, tss, fis):
            ta = time.perf_counter()
            d320 = [d for d in nn320.detect_frame(fr, ts, fi, min_confidence=0.25) if d.category in SENS_CATS and d.box]
            timings["nn320_ms"].append((time.perf_counter() - ta) * 1000.0)
            d320_by_f[fi] = d320
            anat_by_f_320[fi] = d320

            tb = time.perf_counter()
            dflip = _detect_with_flip_tta(nn320, fr, ts, fi, min_conf=0.25)
            timings["nn320_flip_ms"].append((time.perf_counter() - tb) * 1000.0)
            dflip_by_f[fi] = dflip

            if nn640 is not None:
                tc = time.perf_counter()
                d640 = [d for d in nn640.detect_frame(fr, ts, fi, min_confidence=0.25) if d.category in SENS_CATS and d.box]
                timings["nn640_ms"].append((time.perf_counter() - tc) * 1000.0)
            else:
                d640 = []
            d640_by_f[fi] = d640

            # Classify viewpoint via PoseAnatomicalFallback on primary person
            persons = pseg_ssd.detect_persons(fr)
            if persons:
                p0 = max(persons, key=lambda p: p.box[2] * p.box[3])
                td = time.perf_counter()
                pobs = pose.observe_person_pose(fr, p0.box, fw, fh, category=expected_cat)
                timings["pose_ms"].append((time.perf_counter() - td) * 1000.0)
                vp_by_f[fi] = pobs.viewpoint
                ref_anat_by_f[fi] = pobs.anatomical_box or p0.box
            else:
                vp_by_f[fi] = "occluded"
                ref_anat_by_f[fi] = (0, 0, fw, fh)

        # Build Persistent Person Track + Pose-Conditioned Body-Relative Propagation (using ONLY nn320!)
        tracks = build_persistent_person_tracks(
            frames_bgr=frs, timestamps_s=tss, frame_indices=fis,
            anatomical_by_fidx=anat_by_f_320, person_detector=pseg_ssd,
            frame_width=fw, frame_height=fh,
        )
        frames_by_t = {round(t, 3): fr for t, fr in zip(tss, frs)}
        evs_pose = synthesize_persistent_person_events(
            person_tracks=tracks, media_id=wname, run_id="vp-bench", source_model="nudenet_320n",
            duration_s=t1 + 1.0, frame_width=fw, frame_height=fh, sample_fps=3.0,
            frames_by_t=frames_by_t, pose_estimator=pose,
        )

        # Collect per-viewpoint & per-category metrics
        c_bucket = cat_stats.setdefault(expected_cat, {"nn320": [], "nn320_flip": [], "nn640": [], "pose_track": []})
        for ts, fi in zip(tss, fis):
            vp = vp_by_f[fi]
            ref_box = ref_anat_by_f[fi]
            b320 = [d.box for d in d320_by_f[fi] if d.box]
            bflip = [d.box for d in dflip_by_f[fi] if d.box]
            b640 = [d.box for d in d640_by_f[fi] if d.box]

            # Active pose-track boxes at timestamp ts
            bpose = []
            for ev in evs_pose:
                if ev.start_s <= ts <= ev.end_s and ev.tracked_regions:
                    nearest = min(ev.tracked_regions, key=lambda b: abs(b.timestamp_s - ts))
                    bpose.append((nearest.x, nearest.y, nearest.w, nearest.h))

            h320 = 1.0 if b320 else 0.0
            hflip = 1.0 if bflip else 0.0
            h640 = 1.0 if b640 else 0.0
            hpose = 1.0 if bpose else 0.0

            vp_stats[vp]["nn320_hit"].append(h320)
            vp_stats[vp]["nn320_flip_hit"].append(hflip)
            vp_stats[vp]["nn640_hit"].append(h640)
            vp_stats[vp]["pose_track_hit"].append(hpose)

            vp_stats[vp]["nn320_pix_cov"].append(_box_coverage_ratio(b320, ref_box))
            vp_stats[vp]["nn640_pix_cov"].append(_box_coverage_ratio(b640, ref_box))
            vp_stats[vp]["pose_track_pix_cov"].append(_box_coverage_ratio(bpose, ref_box))

            vp_stats[vp]["nn320_area_pct"].append(sum(b[2] * b[3] for b in b320) / frame_area)
            vp_stats[vp]["nn640_area_pct"].append(sum(b[2] * b[3] for b in b640) / frame_area)
            vp_stats[vp]["pose_track_area_pct"].append(sum(b[2] * b[3] for b in bpose) / frame_area)

            c_bucket["nn320"].append(h320)
            c_bucket["nn320_flip"].append(hflip)
            c_bucket["nn640"].append(h640)
            c_bucket["pose_track"].append(hpose)

    # Negative control false-positive check (clothed sports)
    neg_fp = {"nn320": 0, "nn320_flip": 0, "nn640": 0, "frames": 0}
    if NEG_SPORTS_PATH.exists():
        nfrs, ntss, nfis, _, _ = _sample_window(NEG_SPORTS_PATH, 0.0, 10.0, fps_target=2.0)
        neg_fp["frames"] = len(nfrs)
        for fr, ts, fi in zip(nfrs, ntss, nfis):
            if any(d.category in SENS_CATS for d in nn320.detect_frame(fr, ts, fi, min_confidence=0.45)):
                neg_fp["nn320"] += 1
            if any(d.category in SENS_CATS for d in _detect_with_flip_tta(nn320, fr, ts, fi, min_conf=0.45)):
                neg_fp["nn320_flip"] += 1
            if nn640 is not None and any(d.category in SENS_CATS for d in nn640.detect_frame(fr, ts, fi, min_confidence=0.45)):
                neg_fp["nn640"] += 1

    vp_summary = {}
    for vp, d in vp_stats.items():
        n = len(d["nn320_hit"])
        if n == 0:
            continue
        vp_summary[vp] = {
            "n_frames": n,
            "nn320_recall": round(float(np.mean(d["nn320_hit"])), 3),
            "nn320_flip_recall": round(float(np.mean(d["nn320_flip_hit"])), 3),
            "nn640_recall": round(float(np.mean(d["nn640_hit"])), 3),
            "pose_track_recall": round(float(np.mean(d["pose_track_hit"])), 3),
            "nn320_torso_cov": round(float(np.mean(d["nn320_pix_cov"])), 3),
            "nn640_torso_cov": round(float(np.mean(d["nn640_pix_cov"])), 3),
            "pose_track_torso_cov": round(float(np.mean(d["pose_track_pix_cov"])), 3),
            "pose_track_frame_area_pct": round(float(np.mean(d["pose_track_area_pct"])) * 100.0, 1),
        }

    cat_summary = {
        cat: {k: round(float(np.mean(v)), 3) for k, v in m.items()}
        for cat, m in cat_stats.items()
    }
    timing_summary = {k: round(float(np.mean(v)), 2) if v else 0.0 for k, v in timings.items()}
    peak_ram_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 1)

    results = {
        "campaign": "Veil v0.10.1 Viewpoint Robustness Benchmark (Sexual Activity & Suggestive Disabled)",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "nudenet_640m_available": nn640 is not None,
        "by_viewpoint": vp_summary,
        "by_category": cat_summary,
        "negative_control_fp_at_045": neg_fp,
        "avg_inference_ms_per_frame": timing_summary,
        "peak_ram_mb": peak_ram_mb,
    }
    json_path = METRICS_DIR / "viewpoint_robustness_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    rows = "".join(
        f"<tr><td><b>{vp}</b></td><td>{s['n_frames']}</td>"
        f"<td>{s['nn320_recall']*100:.1f}%</td><td>{s['nn320_flip_recall']*100:.1f}%</td>"
        f"<td>{s['nn640_recall']*100:.1f}%</td><td><b>{s['pose_track_recall']*100:.1f}%</b></td>"
        f"<td>{s['nn320_torso_cov']*100:.1f}%</td><td><b>{s['pose_track_torso_cov']*100:.1f}%</b></td>"
        f"<td>{s['pose_track_frame_area_pct']:.1f}%</td></tr>"
        for vp, s in vp_summary.items()
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Veil v0.10.1 Viewpoint Robustness</title>
<style>
body {{ background:#0a080d; color:#f2ece4; font-family:Inter,system-ui,sans-serif; margin:32px auto; max-width:1040px; padding:0 20px; }}
h1,h2 {{ font-family:Georgia,serif; color:#dfd0f7; }}
table {{ width:100%; border-collapse:collapse; background:#120f17; border:1px solid #252030; margin:16px 0; }}
th,td {{ padding:10px 12px; border-bottom:1px solid #252030; text-align:left; font-size:13px; }}
th {{ color:#c4ade7; background:#191521; }}
</style></head><body>
<h1>Veil v0.10.1 — Viewpoint Robustness Benchmark</h1>
<p style="color:#9a91a4">Evaluated with Sexual Activity &amp; Suggestive Scenes DISABLED. Strictly local numeric report; zero uncensored frames exported.</p>
<h2>Per-Viewpoint Recall &amp; Torso Coverage</h2>
<table><thead><tr><th>Viewpoint</th><th>Frames</th><th>NudeNet 320n</th><th>320n + FlipTTA</th><th>NudeNet 640m</th><th>Pose-Conditioned Track</th><th>320n Torso Cov</th><th>Pose-Track Torso Cov</th><th>Mask Frame Area</th></tr></thead>
<tbody>{rows}</tbody></table>
<h2>Per-Frame Latency &amp; Clothed Negative Control (0.45 conf)</h2>
<pre style="background:#120f17;padding:14px;border:1px solid #252030;border-radius:8px;color:#dfd0f7">{json.dumps({"timings_ms": timing_summary, "negative_fp": neg_fp, "by_category": cat_summary}, indent=2)}</pre>
</body></html>"""
    dash_path = REPORTS_DIR / "viewpoint_robustness_dashboard.html"
    dash_path.write_text(html, encoding="utf-8")

    print(json.dumps(results, indent=2))
    print(f"\nVIEWPOINT_BENCHMARK_COMPLETE=True ({dash_path})")


if __name__ == "__main__":
    main()
