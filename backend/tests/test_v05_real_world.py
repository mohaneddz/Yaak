from __future__ import annotations

import subprocess
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient

from veil.db import Database
from veil.detectors.profanity_lexicon import normalize_multilingual_text
from veil.detectors.subtitle_profanity import SubtitleProfanityDetector
from veil.main import create_app


def test_multilingual_en_fr_ar_profanity_and_custom_dictionary(tmp_path):
    """Verify English, French (accent-insensitive), Arabic (diacritic/alef-normalized), and custom terms."""
    assert normalize_multilingual_text("أَحْمَدُ إِنَّهُ شَرْمُوطَة") == "احمد انه شرموطه"
    assert normalize_multilingual_text("Enculé de bâtard!") == "encule de batard!"

    srt = tmp_path / "multilang.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,500\nPutain, quel encule!\n\n"
        "2\n00:00:03,000 --> 00:00:04,500\nيَا أَخِي يَلْعَنُ هَذَا الشَّيْء\n\n"
        "3\n00:00:05,000 --> 00:00:06,500\nThis contains mycustombadword here.\n\n"
        "4\n00:00:07,000 --> 00:00:08,500\nCompletely clean ordinary sentence.\n",
        encoding="utf-8",
    )

    det = SubtitleProfanityDetector()
    evs = det.detect_file(
        srt,
        media_id="m-ml",
        run_id="r-ml",
        languages=["en", "fr", "ar"],
        custom_terms=["mycustombadword"],
    )
    assert len(evs) == 3
    all_matched = {t for e in evs for t in e.metadata["matched_terms"]}
    assert "putain" in all_matched
    assert "encule" in all_matched
    assert "يلعن" in all_matched
    assert "mycustombadword" in all_matched


def test_strict_fail_closed_423_segmented_playback_and_cache_purge(tmp_path):
    """
    Verify:
      - Unprepared /filtered-stream fails closed with HTTP 423 Locked (never falls back to unfiltered).
      - /strict-segment/0 renders and serves HTTP 206 Range MP4 on demand.
      - /api/settings/profanity, /api/events/batch, and /api/system/cache work end-to-end.
    """
    raw = tmp_path / "raw.mp4"
    vid = tmp_path / "seg_test.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 180))
    for i in range(24 * 6):
        frame = np.full((180, 320, 3), (35, 30, 45), dtype=np.uint8)
        if 24 <= i <= 72:
            cv2.rectangle(frame, (90, 40), (210, 130), (255, 0, 255), -1)
        writer.write(frame)
    writer.release()
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-r", "24", "-i", str(raw),
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", "2", "-t", "6", str(vid),
        ],
        check=True,
    )
    raw.unlink(missing_ok=True)

    db = Database(tmp_path / "strict_v05.db")
    app = create_app(db=db)
    client = TestClient(app)

    # Custom profanity API
    r_prof = client.put("/api/settings/profanity", json={"languages": ["en", "fr", "ar"], "custom_terms": ["foobad"]})
    assert r_prof.status_code == 200
    assert "foobad" in client.get("/api/settings/profanity").json()["custom_terms"]

    ing = client.post("/api/media/ingest", json={"file_path": str(vid)}).json()
    mid = ing["id"]
    an = client.post(
        f"/api/media/{mid}/analyze",
        json={"detector_ids": ["synthetic_marker"], "analysis_mode": "thorough", "min_confidence": 0.5},
    ).json()
    ev_ids = [e["id"] for e in an["events"]]
    assert len(ev_ids) >= 1

    # Batch confirm events
    br = client.post("/api/events/batch", json={"event_ids": ev_ids, "review_status": "confirmed"})
    assert br.status_code == 200 and br.json()["updated"] == len(ev_ids)

    # Fail-closed check: unprepared strict stream returns 423 Locked
    r_locked = client.get(f"/api/media/{mid}/filtered-stream?policy_id=default")
    assert r_locked.status_code == 423

    # Segmented strict playback renders & streams segment 0 and segment 1 (O(1) segment_window seek) with HTTP 206
    r_seg0 = client.get(
        f"/api/media/{mid}/strict-segment/0?policy_id=default&segment_duration_s=5",
        headers={"Range": "bytes=0-511"},
    )
    assert r_seg0.status_code == 206
    assert len(r_seg0.content) == 512

    r_seg1 = client.get(
        f"/api/media/{mid}/strict-segment/1?policy_id=default&segment_duration_s=5",
        headers={"Range": "bytes=0-511"},
    )
    assert r_seg1.status_code == 206
    assert len(r_seg1.content) == 512

    # Cache summary & purge
    c1 = client.get("/api/system/cache").json()
    assert c1["filtered_cache_bytes"] > 0
    c2 = client.delete("/api/system/cache").json()
    assert c2["freed_bytes"] > 0
