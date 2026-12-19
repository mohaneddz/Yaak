from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from veil.db import Database, utc_now
from veil.detectors.nudenet_adapter import NudeNetAdapter
from veil.detectors.subtitle_profanity import SubtitleProfanityDetector
from veil.media.probe import extract_best_embedded_subtitle, probe_media
from veil.models import AnalysisMode, AnalysisRunRecord, MediaItem, TimeInterval
from veil.processing.merger import merge_visual_detections
from veil.processing.runner import MODE_PRESETS, _scan_video_ffmpeg_pipe


def benchmark_media_slice(video_path: Path, slice_s: float = 180.0) -> dict:
    p = probe_media(video_path)
    nudenet = NudeNetAdapter()
    sub_det = SubtitleProfanityDetector()

    with tempfile.TemporaryDirectory(prefix="veil_1080p_bench_") as tmp:
        tmp_path = Path(tmp)
        db = Database(tmp_path / "bench.db")
        media = db.upsert_media(
            MediaItem(
                id="m-real",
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
        )

        # Embedded subtitle extraction + profanity scan (if present)
        sub_metrics = None
        if p.embedded_subtitles:
            t0 = time.perf_counter()
            srt_path = extract_best_embedded_subtitle(video_path, tmp_path / "emb.srt")
            extract_ms = (time.perf_counter() - t0) * 1000.0
            if srt_path:
                t1 = time.perf_counter()
                sub_evs = sub_det.detect_file(srt_path, media.id, "r-sub")
                scan_ms = (time.perf_counter() - t1) * 1000.0
                sub_metrics = {
                    "embedded_tracks": len(p.embedded_subtitles),
                    "extract_ms": round(extract_ms, 1),
                    "profanity_scan_ms": round(scan_ms, 1),
                    "profanity_events": len(sub_evs),
                }

        modes_out = {}
        for mode in (AnalysisMode.FAST, AnalysisMode.BALANCED, AnalysisMode.THOROUGH):
            sample_fps, skip_noref, _refine, _ref_fps = MODE_PRESETS[mode]
            t_all = time.perf_counter()
            raw_dets, n_frames, _, _, inline_scenes, prof = _scan_video_ffmpeg_pipe(
                media=media,
                detector=nudenet,
                sample_fps=sample_fps,
                min_confidence=0.35,
                skip_frame_noref=skip_noref,
                start_s=0.0,
                end_s=min(slice_s, p.duration_s),
            )
            t_m = time.perf_counter()
            merged = merge_visual_detections(
                detections=raw_dets,
                media_id=media.id,
                run_id=f"r-{mode.value}",
                source_model=nudenet.DETECTOR_ID,
                duration_s=p.duration_s,
                frame_width=p.width,
                frame_height=p.height,
                sample_fps=sample_fps,
                min_confidence=0.35,
                scene_boundaries=inline_scenes,
            )
            merge_ms = (time.perf_counter() - t_m) * 1000.0

            t_db = time.perf_counter()
            run_rec = AnalysisRunRecord(
                id=f"r-{mode.value}",
                media_id=media.id,
                fingerprint=media.fingerprint,
                detector_id=nudenet.DETECTOR_ID,
                model_version=nudenet.MODEL_VERSION,
                settings_hash=mode.value,
                settings={"mode": mode.value},
                status="completed",
                event_count=len(merged),
                duration_ms=round((time.perf_counter() - t_all) * 1000.0, 2),
                frame_count=n_frames,
                analyzed_intervals=[TimeInterval(start_s=0.0, end_s=min(slice_s, p.duration_s))],
                created_at=utc_now(),
            )
            db.save_analysis_run(run_rec)
            db.replace_events_for_detector(media.id, nudenet.DETECTOR_ID, merged)
            db_ms = (time.perf_counter() - t_db) * 1000.0

            total_s = time.perf_counter() - t_all
            realtime_x = min(slice_s, p.duration_s) / max(0.001, total_s)
            est_full_s = p.duration_s / max(0.001, realtime_x)

            modes_out[mode.value] = {
                "sample_fps": sample_fps,
                "skip_noref": skip_noref,
                "decode_backend": prof["decode_backend"],
                "frames_processed": n_frames,
                "decode_ms": prof["decode_ms"],
                "inference_ms": prof["inference_ms"],
                "merge_track_ms": round(merge_ms, 2),
                "db_write_ms": round(db_ms, 2),
                "total_slice_s": round(total_s, 2),
                "speed_vs_realtime": round(realtime_x, 1),
                "est_full_episode_s": round(est_full_s, 1),
                "inline_scenes_found": len(inline_scenes),
                "events_emitted": len(merged),
            }

        return {
            "filename": p.filename,
            "codec": f"{p.video_codec}/{p.pixel_format}",
            "resolution": f"{p.width}x{p.height}",
            "duration_s": round(p.duration_s, 1),
            "slice_benchmarked_s": min(slice_s, p.duration_s),
            "browser_compatible": p.browser_compatible,
            "audio_streams": p.audio_stream_count,
            "subtitles": sub_metrics,
            "modes": modes_out,
        }


def main() -> None:
    targets = [
        Path(r"D:\Videos\Series & Movies\S02\Dark.S02E01.Anfänge.und.Enden.DUAL-AUDIO.GER-ENG.1080p.10bit.WEBRip.6CH.x265.HEVC-PSA.mkv"),
        Path(r"D:\Videos\Series & Movies\Better.Call.Saul.S01.1080p.NF.WEB-DL\Better.Call.Saul.S01E01.1080p.NF.WEB-DL.mp4"),
    ]
    out = []
    for t in targets:
        if t.exists():
            out.append(benchmark_media_slice(t, slice_s=180.0))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
