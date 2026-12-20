from __future__ import annotations

import hashlib
import json
import math
import shutil
import threading
from pathlib import Path

from veil.config import DATA_DIR, FILTERED_CACHE_DIR, THUMBNAIL_DIR
from veil.export.renderer import render_filtered_export
from veil.models import EditManifest, MediaItem, TimeInterval

_SEGMENT_LOCKS_GUARD = threading.Lock()
_SEGMENT_LOCKS: dict[str, threading.Lock] = {}


def _get_lock(key: str) -> threading.Lock:
    with _SEGMENT_LOCKS_GUARD:
        lock = _SEGMENT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SEGMENT_LOCKS[key] = lock
        return lock


def compute_manifest_hash(manifest: EditManifest) -> str:
    """Deterministic hash of all active edits in a manifest for strict-playback caching."""
    payload = {
        "source_fingerprint": manifest.source_fingerprint,
        "visual_ops": [op.model_dump() for op in manifest.visual_ops],
        "audio_ops": [op.model_dump() for op in manifest.audio_ops],
        "skip_intervals": [iv.model_dump() for iv in manifest.skip_intervals],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def get_cached_filtered_path(
    media: MediaItem,
    manifest: EditManifest,
    cache_dir: Path | None = None,
) -> tuple[Path, str]:
    cdir = (cache_dir or FILTERED_CACHE_DIR).resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    mhash = compute_manifest_hash(manifest)
    filename = f"{media.fingerprint[:16]}_{mhash}.mp4"
    return cdir / filename, mhash


def prepare_cached_filtered_media(
    media: MediaItem,
    manifest: EditManifest,
    cache_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """
    Pre-render (or return cached) browser-native filtered MP4 with all visual masks,
    audio mutes/bleeps, and interval skips baked into the bitstream.
    """
    cached_path, mhash = get_cached_filtered_path(media, manifest, cache_dir=cache_dir)
    if cached_path.exists() and cached_path.stat().st_size > 1024:
        return {
            "ready": True,
            "cached": True,
            "manifest_hash": mhash,
            "file_path": str(cached_path),
            "size_bytes": cached_path.stat().st_size,
            "render_time_s": 0.0,
        }

    res = render_filtered_export(
        media=media,
        manifest=manifest,
        output_dir=cached_path.parent,
        output_filename=cached_path.name,
        prefer_nvenc=False,
        cancel_event=cancel_event,
    )
    return {
        "ready": True,
        "cached": False,
        "manifest_hash": mhash,
        "file_path": res.output_video_path,
        "size_bytes": Path(res.output_video_path).stat().st_size,
        "render_time_s": res.render_time_s,
        "av_sync_drift_ms": res.av_sync_drift_ms,
    }


def _slice_manifest_for_segment(
    manifest: EditManifest,
    seg_start_s: float,
    seg_end_s: float,
) -> EditManifest:
    """
    Construct a local-time [0, seg_len] sub-manifest covering [seg_start_s, seg_end_s]
    so FFmpeg can fast-seek directly to seg_start_s in O(1) time even at minute 100 of a 2h film.
    """
    seg_len = round(max(0.1, seg_end_s - seg_start_s), 3)
    kept: list[TimeInterval] = []
    for k in manifest.keep_segments:
        s = max(seg_start_s, k.start_s)
        e = min(seg_end_s, k.end_s)
        if e - s > 0.04:
            kept.append(TimeInterval(start_s=round(s - seg_start_s, 3), end_s=round(e - seg_start_s, 3)))

    skips: list[TimeInterval] = []
    for sk in manifest.skip_intervals:
        s = max(seg_start_s, sk.start_s)
        e = min(seg_end_s, sk.end_s)
        if e - s > 0.04:
            skips.append(TimeInterval(start_s=round(s - seg_start_s, 3), end_s=round(e - seg_start_s, 3)))

    vis_ops = []
    for op in manifest.visual_ops:
        if op.end_s > seg_start_s and op.start_s < seg_end_s:
            shifted_regions = [
                b.model_copy(update={"timestamp_s": round(max(0.0, b.timestamp_s - seg_start_s), 3)})
                for b in op.regions
                if b.timestamp_s >= seg_start_s - 0.5 and b.timestamp_s <= seg_end_s + 0.5
            ]
            vis_ops.append(
                op.model_copy(
                    update={
                        "start_s": round(max(0.0, op.start_s - seg_start_s), 3),
                        "end_s": round(min(seg_len, op.end_s - seg_start_s), 3),
                        "regions": shifted_regions,
                    }
                )
            )

    aud_ops = [
        op.model_copy(
            update={
                "start_s": round(max(0.0, op.start_s - seg_start_s), 3),
                "end_s": round(min(seg_len, op.end_s - seg_start_s), 3),
            }
        )
        for op in manifest.audio_ops
        if op.end_s > seg_start_s and op.start_s < seg_end_s
    ]

    return manifest.model_copy(
        update={
            "source_duration_s": seg_len,
            "visual_ops": vis_ops,
            "audio_ops": aud_ops,
            "skip_intervals": skips,
            "keep_segments": kept,
            "expected_output_duration_s": round(sum(k.end_s - k.start_s for k in kept), 3),
        }
    )


def prepare_strict_segment(
    media: MediaItem,
    manifest: EditManifest,
    segment_index: int,
    segment_duration_s: float = 15.0,
    cache_dir: Path | None = None,
) -> dict:
    """
    Pre-render (or serve from cache) a single filtered segment [i*D, (i+1)*D] so
    strict viewing can begin in <1s without rendering an entire feature-length movie first.
    Fails closed if the segment has no kept content or rendering fails.
    """
    total_segments = max(1, int(math.ceil(media.duration_s / segment_duration_s)))
    if segment_index < 0 or segment_index >= total_segments:
        raise ValueError(f"Segment index {segment_index} out of range (0..{total_segments - 1})")

    seg_start = round(segment_index * segment_duration_s, 3)
    seg_end = round(min(media.duration_s, (segment_index + 1) * segment_duration_s), 3)
    mhash = compute_manifest_hash(manifest)
    seg_dir = (cache_dir or FILTERED_CACHE_DIR).resolve() / f"{media.fingerprint[:16]}_{mhash}_segs"
    seg_dir.mkdir(parents=True, exist_ok=True)
    seg_file = seg_dir / f"seg_{segment_index:04d}.mp4"

    lock = _get_lock(str(seg_file))
    with lock:
        if seg_file.exists() and seg_file.stat().st_size > 1024:
            return {
                "ready": True,
                "cached": True,
                "segment_index": segment_index,
                "total_segments": total_segments,
                "start_s": seg_start,
                "end_s": seg_end,
                "file_path": str(seg_file),
                "size_bytes": seg_file.stat().st_size,
            }

        sub_manifest = _slice_manifest_for_segment(manifest, seg_start, seg_end)
        if not sub_manifest.keep_segments:
            return {
                "ready": False,
                "skipped_entire_segment": True,
                "segment_index": segment_index,
                "total_segments": total_segments,
                "start_s": seg_start,
                "end_s": seg_end,
                "file_path": None,
            }

        res = render_filtered_export(
            media=media,
            manifest=sub_manifest,
            output_dir=seg_dir,
            output_filename=seg_file.name,
            prefer_nvenc=False,
            segment_window=(seg_start, seg_end),
        )
        return {
            "ready": True,
            "cached": False,
            "segment_index": segment_index,
            "total_segments": total_segments,
            "start_s": seg_start,
            "end_s": seg_end,
            "file_path": res.output_video_path,
            "size_bytes": Path(res.output_video_path).stat().st_size,
            "render_time_s": res.render_time_s,
        }


def prefetch_strict_segment_async(
    media: MediaItem,
    manifest: EditManifest,
    segment_index: int,
    segment_duration_s: float = 15.0,
) -> None:
    total = max(1, int(math.ceil(media.duration_s / segment_duration_s)))
    if segment_index >= total:
        return

    def _worker() -> None:
        try:
            prepare_strict_segment(media, manifest, segment_index, segment_duration_s)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def _dir_size_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def get_cache_summary() -> dict:
    filtered_bytes = _dir_size_bytes(FILTERED_CACHE_DIR)
    thumb_bytes = _dir_size_bytes(THUMBNAIL_DIR)
    sub_bytes = _dir_size_bytes(DATA_DIR / "subtitles") + _dir_size_bytes(DATA_DIR / "transcripts")
    return {
        "filtered_cache_bytes": filtered_bytes,
        "thumbnails_bytes": thumb_bytes,
        "subtitles_bytes": sub_bytes,
        "total_bytes": filtered_bytes + thumb_bytes + sub_bytes,
    }


def clear_filtered_cache() -> dict:
    freed = _dir_size_bytes(FILTERED_CACHE_DIR)
    if FILTERED_CACHE_DIR.exists():
        shutil.rmtree(FILTERED_CACHE_DIR, ignore_errors=True)
    FILTERED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return {"freed_bytes": freed, **get_cache_summary()}
