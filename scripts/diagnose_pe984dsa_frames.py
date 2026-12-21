"""Frame-level forensic trace on pe984dsa.mp4 around 08:22, 11:00, 11:17, 11:20.

Strictly local: writes ONLY numeric traces and summary metrics JSON.
Never writes or exports uncensored source frames.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"D:\Programming\Desktop\Tauri\Personal\Veil")
sys.path.insert(0, str(ROOT / "backend"))

from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.person_segmenter import PersonSegmenterAdapter
from veil.detectors.semantic_temporal import SemanticTemporalAdapter

VIDEO_PATH = Path(
    r"D:\Videos\Resolve Project Backups\5396f269-1c1b-4307-a7b4-5583d5e8f1d9"
    r"\03d2e519-493b-46c6-b923-37f9ab3784a2\.logs\db\pe984dsa.mp4"
)
DB_PATH = ROOT / "data" / "veil.db"
OUT_PATH = Path(r"D:\Downloads\Tests\VEIL\Reliability\01_Diagnostics\pe984dsa_frame_forensics.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def analyze_db_box_jitter(mid: str) -> dict:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    evs = [dict(r) for r in conn.execute("SELECT * FROM events WHERE media_id=? ORDER BY start_s", (mid,)).fetchall()]
    stats = {}
    for label, w0, w1 in [("08:22", 495.0, 512.0), ("11:00_11:20", 655.0, 690.0)]:
        window_stats = []
        for ev in evs:
            if ev["end_s"] < w0 or ev["start_s"] > w1:
                continue
            tr = [b for b in json.loads(ev.get("tracked_regions_json") or "[]") if w0 <= b["timestamp_s"] <= w1]
            if len(tr) < 2:
                continue
            areas = [max(1, b["w"] * b["h"]) for b in tr]
            rel_jumps = [abs(areas[i] - areas[i - 1]) / max(1.0, areas[i - 1]) for i in range(1, len(areas))]
            shrink_jumps = [
                (areas[i - 1] - areas[i]) / max(1.0, areas[i - 1])
                for i in range(1, len(areas))
                if areas[i] < areas[i - 1]
            ]
            window_stats.append({
                "event_id": ev["id"][:8],
                "category": ev["category"],
                "n_boxes": len(tr),
                "min_area_px": min(areas),
                "max_area_px": max(areas),
                "area_ratio_max_min": round(max(areas) / max(1, min(areas)), 2),
                "mean_step_rel_change": round(float(np.mean(rel_jumps)), 4),
                "max_step_rel_change": round(float(np.max(rel_jumps)), 4),
                "max_single_step_shrink": round(float(max(shrink_jumps)), 4) if shrink_jumps else 0.0,
            })
        stats[label] = window_stats
    return stats


def main() -> None:
    mid = "ba3bc827-c59e-44d1-b91e-eeaf07f2fe9b"
    db_jitter = analyze_db_box_jitter(mid)

    nudenet = NudeNetAdapter()
    pseg = PersonSegmenterAdapter(backend="ssdlite", min_person_conf=0.30)
    pseg.ensure_loaded()
    sem = SemanticTemporalAdapter()
    sem.ensure_loaded()

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    step = max(1, int(round(fps / 4.0)))  # 4 fps dense forensic probe

    intervals = [
        ("08:22", 498.0, 508.0),
        ("11:00", 656.0, 666.0),
        ("11:17_11:20", 674.0, 686.0),
    ]

    forensics: dict = {"db_box_jitter": db_jitter, "intervals": {}}
    for name, t0, t1 in intervals:
        fi0 = int(round(t0 * fps))
        fi1 = int(round(t1 * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi0)
        frs, tss, fis = [], [], []
        fi = fi0
        while fi <= fi1:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            if (fi - fi0) % step == 0:
                frs.append(fr)
                tss.append(round(fi / fps, 3))
                fis.append(fi)
            fi += 1

        sem_scores = sem.score_batch(frs, tss, fis)
        frames_out = []
        nn_hits = 0
        person_hits = 0
        sex_margins = []
        rev_margins = []
        for fr, ts, fidx, sc in zip(frs, tss, fis, sem_scores):
            ndets = nudenet.detect_frame(fr, ts, fidx)
            pdets = pseg.detect_persons(fr)
            if ndets:
                nn_hits += 1
            if pdets:
                person_hits += 1
            sm_sex = round(sc.margins.get("sexual_activity", -1.0), 4)
            sm_sug = round(sc.margins.get("suggestive_scene", -1.0), 4)
            sm_rev = round(sc.margins.get("revealing_clothing", -1.0), 4)
            sm_par = round(sc.margins.get("nudity_partial", -1.0), 4)
            sex_margins.append(sm_sex)
            rev_margins.append(sm_rev)
            frames_out.append({
                "t": ts,
                "n_nudenet": len(ndets),
                "nudenet": [
                    {"cat": d.category, "lbl": d.raw_label, "conf": round(d.confidence, 3), "box": list(d.box) if d.box else None}
                    for d in ndets
                ],
                "n_persons": len(pdets),
                "person_boxes": [[*p.box, round(p.confidence, 3)] for p in pdets],
                "sem_margins": {"sex": sm_sex, "sug": sm_sug, "rev": sm_rev, "par": sm_par},
                "sem_top_neg": sc.top_negative,
            })

        summary = {
            "n_frames_probed": len(frs),
            "nudenet_hit_rate": round(nn_hits / max(1, len(frs)), 3),
            "person_hit_rate": round(person_hits / max(1, len(frs)), 3),
            "max_sex_margin": max(sex_margins) if sex_margins else -1.0,
            "mean_sex_margin": round(float(np.mean(sex_margins)), 4) if sex_margins else -1.0,
            "max_rev_margin": max(rev_margins) if rev_margins else -1.0,
            "frames": frames_out,
        }
        forensics["intervals"][name] = summary
        print(
            f"[{name}] frames={len(frs)} nudenet_hit={summary['nudenet_hit_rate']:.1%} "
            f"person_hit={summary['person_hit_rate']:.1%} "
            f"sex_margin(max={summary['max_sex_margin']:+.3f}, mean={summary['mean_sex_margin']:+.3f}) "
            f"rev_margin(max={summary['max_rev_margin']:+.3f})"
        )

    cap.release()
    OUT_PATH.write_text(json.dumps(forensics, indent=2), encoding="utf-8")
    print("\nDB BOX JITTER SUMMARY:")
    print(json.dumps(db_jitter, indent=2))
    print(f"Saved frame forensics to {OUT_PATH}")


if __name__ == "__main__":
    main()
