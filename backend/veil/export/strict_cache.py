from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from veil.config import FILTERED_CACHE_DIR
from veil.export.renderer import render_filtered_export
from veil.models import EditManifest, MediaItem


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
    Eliminates any possibility of transient client-side overlay/seek/buffer leaks.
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
