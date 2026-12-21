"""Forensic diagnostic script for Veil v0.10.0 on pe984dsa.mp4.

Strictly local: saves only numeric traces, event metadata, and diagnostics JSON.
Never writes or exposes uncensored source frames.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(r"D:\Programming\Desktop\Tauri\Personal\Veil")
DB_PATH = ROOT / "data" / "veil.db"
OUT_DIR = Path(r"D:\Downloads\Tests\VEIL\Reliability\01_Diagnostics")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    print("TABLES:", tables)

    media_rows = [dict(r) for r in conn.execute("SELECT * FROM media_items").fetchall()]
    target = None
    for m in media_rows:
        if "pe984" in (m.get("filename") or "").lower() or "pe984" in (m.get("file_path") or "").lower():
            target = m
            break

    if not target:
        print("pe984dsa.mp4 NOT found in media_items! Available:", [m.get("filename") for m in media_rows])
        sys.exit(1)

    mid = target["id"]
    print("TARGET MEDIA:", json.dumps({k: target[k] for k in ("id", "filename", "file_path", "duration_s", "width", "height", "fps")}, indent=2))
    print("SOURCE EXISTS:", Path(target["file_path"]).exists())

    runs = [dict(r) for r in conn.execute("SELECT * FROM analysis_runs WHERE media_id = ?", (mid,)).fetchall()]
    print(f"ANALYSIS RUNS ({len(runs)}):")
    for r in runs:
        print(" ", r["id"][:8], r["detector_id"], r["status"], r["settings_json"])

    events = [dict(r) for r in conn.execute("SELECT * FROM events WHERE media_id = ? ORDER BY start_s", (mid,)).fetchall()]
    print(f"TOTAL EVENTS IN DB: {len(events)}")

    windows = [
        ("08:22", 495.0, 512.0),
        ("11:00", 652.0, 670.0),
        ("11:17", 670.0, 685.0),
        ("11:20", 675.0, 692.0),
    ]

    report = {
        "media": {k: target[k] for k in ("id", "filename", "file_path", "duration_s", "width", "height", "fps")},
        "source_exists": Path(target["file_path"]).exists(),
        "runs": runs,
        "total_events": len(events),
        "window_events": {},
    }

    for label, w0, w1 in windows:
        hits = []
        for ev in events:
            if ev["end_s"] >= w0 and ev["start_s"] <= w1:
                tr = json.loads(ev.get("tracked_regions_json") or "[]")
                meta = json.loads(ev.get("metadata_json") or "{}")
                pr = meta.get("person_regions") or []
                hits.append({
                    "id": ev["id"],
                    "category": ev["category"],
                    "start_s": ev["start_s"],
                    "end_s": ev["end_s"],
                    "confidence": ev["confidence"],
                    "source_model": ev["source_model"],
                    "uncertain": bool(ev["uncertain"]),
                    "n_tracked_boxes": len(tr),
                    "n_person_boxes": len(pr),
                    "box_time_span": [tr[0]["timestamp_s"], tr[-1]["timestamp_s"]] if tr else None,
                    "person_time_span": [pr[0]["timestamp_s"], pr[-1]["timestamp_s"]] if pr else None,
                    "meta_keys": list(meta.keys()),
                    "track_id": meta.get("track_id"),
                    "localization_reliable": meta.get("localization_reliable"),
                    "raw_labels": meta.get("raw_labels"),
                })
        report["window_events"][label] = hits
        print(f"\n=== Window {label} [{w0:.1f}s - {w1:.1f}s] ({len(hits)} events) ===")
        for h in hits:
            print(
                f"  {h['category']:20s} [{h['start_s']:6.2f}s - {h['end_s']:6.2f}s] "
                f"conf={h['confidence']:.2f} model={h['source_model']} "
                f"boxes={h['n_tracked_boxes']} pboxes={h['n_person_boxes']} "
                f"loc_rel={h['localization_reliable']} track={h['track_id']}"
            )

    out_path = OUT_DIR / "pe984dsa_db_trace.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved DB trace to {out_path}")


if __name__ == "__main__":
    main()
