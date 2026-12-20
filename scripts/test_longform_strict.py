from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
import psutil
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from veil.db import Database, utc_now
from veil.export.strict_cache import compute_manifest_hash, prepare_strict_segment
from veil.main import create_app
from veil.media.probe import probe_media
from veil.models import (
    EventRecord,
    MediaItem,
    PolicyAction,
    PolicyRecord,
    PolicyRule,
    ReviewStatus,
    TrackedBox,
)
from veil.policy.manifest import compile_edit_manifest

OUT_FILE = Path(r"D:\Downloads\VEIL\09_Independent_Validation\05_LongForm_Strict_Playback\longform_strict_report.json")
FILM_2H = Path(r"D:\Videos\Series & Movies\The.Uprising.2026.1080p.WEBRip.10Bit.DDP5.1.x265-NeoNoir.mkv")
DUAL_AUDIO_MKV = Path(r"D:\Videos\Series & Movies\S02\Dark.S02E01.Anfänge.und.Enden.DUAL-AUDIO.GER-ENG.1080p.10bit.WEBRip.6CH.x265.HEVC-PSA.mkv")


def main() -> None:
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)

    with tempfile.TemporaryDirectory(prefix="veil_longform_") as tmp:
        tmp_path = Path(tmp)
        cache_dir = tmp_path / "strict_cache"
        db = Database(tmp_path / "lf.db")
        app = create_app(db=db)
        client = TestClient(app)

        # 1. Test 2.1-hour (128-min) 1080p 10-bit HEVC + DDP5.1 film
        t_ing = time.perf_counter()
        ing = client.post("/api/media/ingest", json={"file_path": str(FILM_2H)}).json()
        ingest_ms = round((time.perf_counter() - t_ing) * 1000.0, 1)
        media = db.get_media(ing["id"])
        assert media is not None

        # Inject representative events at 00:05, 40:05 (seg 160), 40:18 (seg 161), and 100:05 (seg 400)
        test_events = [
            EventRecord(
                id="ev-early", media_id=media.id, run_id="r", category="nudity_explicit",
                raw_label="SYNTH_TEST", start_s=4.0, end_s=7.0, confidence=0.9, source_model="test",
                tracked_regions=[TrackedBox(timestamp_s=5.0, x=400, y=200, w=300, h=220)],
                review_status=ReviewStatus.CONFIRMED,
            ),
            EventRecord(
                id="ev-mid-mask", media_id=media.id, run_id="r", category="nudity_explicit",
                raw_label="SYNTH_TEST", start_s=2404.0, end_s=2408.0, confidence=0.9, source_model="test",
                tracked_regions=[TrackedBox(timestamp_s=2405.0, x=500, y=250, w=320, h=240)],
                review_status=ReviewStatus.CONFIRMED,
            ),
            EventRecord(
                id="ev-mid-skip", media_id=media.id, run_id="r", category="kissing",
                raw_label="SYNTH_TEST", start_s=2417.0, end_s=2420.0, confidence=0.9, source_model="test",
                review_status=ReviewStatus.CONFIRMED,
            ),
            EventRecord(
                id="ev-late-mute", media_id=media.id, run_id="r", category="profanity",
                raw_label="SYNTH_TEST", start_s=6004.0, end_s=6007.0, confidence=0.9, source_model="test",
                review_status=ReviewStatus.CONFIRMED,
            ),
        ]

        pol1 = PolicyRecord(
            id="p1",
            name="LongForm Strict Policy 1",
            rules={
                "nudity_explicit": PolicyRule(category="nudity_explicit", action=PolicyAction.COVER_REGION, min_confidence=0.4, padding_s=0.0),
                "kissing": PolicyRule(category="kissing", action=PolicyAction.SKIP_INTERVAL, min_confidence=0.4, padding_s=0.0),
                "profanity": PolicyRule(category="profanity", action=PolicyAction.MUTE_AUDIO, min_confidence=0.4, padding_s=0.0),
            },
            updated_at=utc_now(),
        )
        man1 = compile_edit_manifest(media, test_events, pol1)
        hash1 = compute_manifest_hash(man1)

        # Render early (00:00), mid (40:00 + 40:15 boundary), and late (100:00) 15s segments
        seg_results = []
        total_cache_bytes = 0
        for seg_idx in (0, 160, 161, 400):
            t0 = time.perf_counter()
            info = prepare_strict_segment(media, man1, seg_idx, segment_duration_s=15.0, cache_dir=cache_dir)
            cold_s = round(time.perf_counter() - t0, 3)

            t1 = time.perf_counter()
            warm = prepare_strict_segment(media, man1, seg_idx, segment_duration_s=15.0, cache_dir=cache_dir)
            warm_ms = round((time.perf_counter() - t1) * 1000.0, 2)

            p_seg = probe_media(info["file_path"])
            drift_ms = round(abs((p_seg.video_duration_s or p_seg.duration_s) - p_seg.audio_duration_s) * 1000.0, 2) if p_seg.audio_duration_s else None
            total_cache_bytes += info["size_bytes"]
            seg_results.append({
                "segment_index": seg_idx,
                "source_window_s": [info["start_s"], info["end_s"]],
                "cold_render_s": cold_s,
                "warm_cache_hit_ms": warm_ms,
                "warm_cached": warm["cached"],
                "output_duration_s": round(p_seg.duration_s, 3),
                "av_sync_drift_ms": drift_ms,
                "size_mb": round(info["size_bytes"] / (1024 ** 2), 2),
            })

        # Policy change -> cache invalidation check
        pol2 = pol1.model_copy(
            update={
                "rules": {
                    **pol1.rules,
                    "nudity_explicit": PolicyRule(category="nudity_explicit", action=PolicyAction.BLUR_REGION, min_confidence=0.4, padding_s=0.0),
                }
            }
        )
        man2 = compile_edit_manifest(media, test_events, pol2)
        hash2 = compute_manifest_hash(man2)

        # Fail-closed check on unprepared full filtered-stream
        r_423 = client.get(f"/api/media/{media.id}/filtered-stream?policy_id=default")

        # 2. Multi-audio track preservation check on 54-min dual-audio MKV (Dark, seg 60 @ 15:00)
        dual_ing = client.post("/api/media/ingest", json={"file_path": str(DUAL_AUDIO_MKV)}).json()
        dual_media = db.get_media(dual_ing["id"])
        assert dual_media is not None
        dual_man = compile_edit_manifest(dual_media, [], pol1)
        t_dual = time.perf_counter()
        dual_seg = prepare_strict_segment(dual_media, dual_man, segment_index=60, segment_duration_s=15.0, cache_dir=cache_dir)
        dual_render_s = round(time.perf_counter() - t_dual, 3)
        dual_probe = probe_media(dual_seg["file_path"])

        report = {
            "film": {
                "filename": media.filename,
                "duration_min": round(media.duration_s / 60.0, 1),
                "codec": f"{media.video_codec}/{media.audio_codec}",
                "ingest_ms": ingest_ms,
                "total_15s_segments": int(media.duration_s // 15) + 1,
            },
            "segments_tested": seg_results,
            "cache_growth_4_segments_mb": round(total_cache_bytes / (1024 ** 2), 2),
            "est_full_2h_cache_gb": round((total_cache_bytes / 4.0) * (media.duration_s / 15.0) / (1024 ** 3), 2),
            "policy_change_invalidates_hash": hash1 != hash2,
            "fail_closed_unprepared_http_status": r_423.status_code,
            "dual_audio_mkv_seg60": {
                "filename": dual_media.filename,
                "render_s": dual_render_s,
                "input_audio_streams": dual_media.audio_stream_count,
                "output_audio_streams": dual_probe.audio_stream_count,
            },
            "sustained_cpu_pct": proc.cpu_percent(interval=None),
            "process_ram_mb": round(proc.memory_info().rss / (1024 ** 2), 1),
        }
        OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        OUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
