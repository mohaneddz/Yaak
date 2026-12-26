from __future__ import annotations

import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel


class BatchDeleteMediaRequest(BaseModel):
    media_ids: list[str]

from veil import __version__
from veil.config import API_HOST, API_PORT, ensure_dirs
from veil.db import Database, utc_now
from veil.detectors.registry import list_all_detectors
from veil.detectors.scene_detect import detect_scene_boundaries
from veil.diagnostics import collect_system_diagnostics
from veil.export.renderer import render_filtered_export
from veil.export.strict_cache import (
    clear_filtered_cache,
    get_cache_summary,
    get_cached_filtered_path,
    prefetch_strict_segment_async,
    prepare_cached_filtered_media,
    prepare_strict_segment,
)
from veil.jobs import job_registry
from veil.media.probe import probe_media
from veil.media.thumbnails import extract_preview_frame
from veil.models import (
    AnalysisRequest,
    CoverageReport,
    EditManifest,
    EventRecord,
    EventUpdateRequest,
    ExportRequest,
    ExportResult,
    MediaIngestRequest,
    MediaItem,
    PolicyRecord,
    PolicyUpdateRequest,
)
from veil.policy.manifest import compile_edit_manifest, compute_coverage_report
from veil.processing.progressive import progressive_manager, screen_frame_at_pts
from veil.processing.runner import run_analysis, run_shared_visual_and_parallel_audio


class LookaheadRequest(BaseModel):
    position_s: float = 0.0
    window_s: float = 25.0
    continue_background: bool = True
    sample_fps: float = 2.0
    wait_first_chunk: bool = False


class PolicyCreateRequest(BaseModel):
    name: str
    clone_from_id: str | None = "default"


class PolicyRenameRequest(BaseModel):
    name: str

ALLOWED_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
]


def _validate_local_file_path(raw_path: str) -> Path:
    if not raw_path or "\x00" in raw_path:
        raise HTTPException(status_code=400, detail="Invalid file path")
    p = Path(raw_path).expanduser().resolve()
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {p}")
    if not p.is_file():
        raise HTTPException(status_code=400, detail=f"Path is not a regular file: {p}")
    return p


def create_app(db: Database | None = None, api_token: str | None = None) -> FastAPI:
    ensure_dirs()
    database = db or Database()
    required_token = api_token if api_token is not None else os.environ.get("VEIL_API_TOKEN")

    app = FastAPI(
        title="Yaak Local API",
        version=__version__,
        description="Local-first, loopback-only API for Yaak AI media filtering.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Veil-Token", "Access-Control-Request-Private-Network"],
    )

    @app.middleware("http")
    async def add_pna_header(request: Request, call_next):
        try:
            response = await call_next(request)
        except Exception as exc:
            from fastapi.responses import JSONResponse
            response = JSONResponse(
                status_code=500,
                content={"detail": f"{type(exc).__name__}: {exc}"},
            )
            origin = request.headers.get("origin")
            if origin and origin in ALLOWED_ORIGINS:
                response.headers["Access-Control-Allow-Origin"] = origin
        if request.headers.get("access-control-request-private-network") == "true" or request.headers.get("origin", "").endswith("tauri.localhost"):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    def _check_token(x_veil_token: str | None) -> None:
        if required_token and x_veil_token != required_token:
            raise HTTPException(status_code=401, detail="Invalid or missing X-Veil-Token")

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "bind_host": API_HOST,
            "bind_port": API_PORT,
            "local_only": True,
            "token_protected": bool(required_token),
        }

    @app.get("/api/detectors")
    def get_detectors():
        return {"detectors": [d.model_dump() for d in list_all_detectors()]}

    @app.get("/api/system/diagnostics")
    def system_diagnostics(x_veil_token: str | None = Header(default=None)) -> dict:
        _check_token(x_veil_token)
        return collect_system_diagnostics()

    @app.get("/api/system/cache")
    def system_cache(x_veil_token: str | None = Header(default=None)) -> dict:
        _check_token(x_veil_token)
        summary = get_cache_summary()
        summary["analysis_runs_count"] = database.count_analysis_runs()
        return summary

    @app.delete("/api/system/cache")
    def purge_system_cache(x_veil_token: str | None = Header(default=None)) -> dict:
        _check_token(x_veil_token)
        res = clear_filtered_cache()
        summary = get_cache_summary()
        summary["analysis_runs_count"] = database.count_analysis_runs()
        return {**res, **summary}

    @app.delete("/api/system/analysis-cache")
    def purge_analysis_cache(
        media_id: str | None = Query(default=None),
        preserve_manual: bool = Query(default=True),
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        res = database.clear_analysis_cache(media_id=media_id, preserve_manual=preserve_manual)
        return {**res, "analysis_runs_count": database.count_analysis_runs()}

    @app.get("/api/settings/app")
    def get_app_settings(x_veil_token: str | None = Header(default=None)) -> dict:
        _check_token(x_veil_token)
        return {
            "use_cached_analysis": bool(database.get_app_setting("use_cached_analysis", True)),
            "viewing_protection_mode": str(database.get_app_setting("viewing_protection_mode", "unfiltered")),
            "pending_behavior": str(database.get_app_setting("pending_behavior", "blur")),
            "low_conf_behavior": str(database.get_app_setting("low_conf_behavior", "manual_review")),
            "error_behavior": str(database.get_app_setting("error_behavior", "cover")),
            "lookahead_window_s": float(database.get_app_setting("lookahead_window_s", 25.0)),
        }

    @app.put("/api/settings/app")
    def put_app_settings(payload: dict, x_veil_token: str | None = Header(default=None)) -> dict:
        _check_token(x_veil_token)
        for key in (
            "use_cached_analysis",
            "viewing_protection_mode",
            "pending_behavior",
            "low_conf_behavior",
            "error_behavior",
            "lookahead_window_s",
        ):
            if key in payload:
                database.save_app_setting(key, payload[key])
        return get_app_settings(x_veil_token)

    @app.get("/api/settings/profanity")
    def get_profanity_settings(x_veil_token: str | None = Header(default=None)) -> dict:
        _check_token(x_veil_token)
        from veil.detectors.profanity_lexicon import PROFANITY_LEXICONS
        cfg = database.get_profanity_settings()
        return {
            **cfg,
            "builtin_counts": {k: len(v) for k, v in PROFANITY_LEXICONS.items()},
        }

    @app.get("/api/settings/profanity/words")
    def get_profanity_words(
        lang: str = Query(default="darija"),
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        from veil.detectors.profanity_lexicon import PROFANITY_LEXICONS
        key = lang.strip().lower()
        words = PROFANITY_LEXICONS.get(key, [])
        return {"language": key, "count": len(words), "words": words}

    @app.put("/api/settings/profanity")
    def update_profanity_settings(
        payload: dict,
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        from veil.detectors.profanity_lexicon import PROFANITY_LEXICONS
        langs = payload.get("languages") or ["en", "fr", "ar", "darija"]
        custom = payload.get("custom_terms") or []
        allowed = payload.get("allowed_terms") or []
        saved = database.save_profanity_settings(langs, custom, allowed)
        return {
            **saved,
            "builtin_counts": {k: len(v) for k, v in PROFANITY_LEXICONS.items()},
        }

    @app.post("/api/system/free-memory")
    def free_system_memory(
        unload_models: bool = Query(default=True),
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        from veil.detectors.registry import release_heavy_vram
        return release_heavy_vram(unload_models=unload_models)

    @app.post("/api/system/pick-file")
    def pick_local_file(
        kind: str = Query(default="video", pattern="^(video|subtitle)$"),
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        """Open a native OS file picker on the local desktop and return the selected path."""
        _check_token(x_veil_token)
        if sys.platform == "win32":
            file_filter = (
                "Video files (*.mp4;*.mkv;*.mov;*.webm;*.avi;*.m4v)|*.mp4;*.mkv;*.mov;*.webm;*.avi;*.m4v|All files (*.*)|*.*"
                if kind == "video"
                else "Subtitle files (*.srt;*.vtt;*.ass;*.ssa)|*.srt;*.vtt;*.ass;*.ssa|All files (*.*)|*.*"
            )
            title = "Select Video File" if kind == "video" else "Select Subtitle File"
            ps_script = (
                "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                "$OutputEncoding = [System.Text.Encoding]::UTF8; "
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$owner = New-Object System.Windows.Forms.Form; "
                "$owner.TopMost = $true; $owner.StartPosition = 'CenterScreen'; "
                "$dlg = New-Object System.Windows.Forms.OpenFileDialog; "
                f"$dlg.Title = '{title}'; "
                f"$dlg.Filter = '{file_filter}'; "
                "$dlg.Multiselect = $false; "
                "if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { "
                "  Write-Output $dlg.FileName "
                "}; "
                "$owner.Dispose()"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            chosen = proc.stdout.strip()
            return {"path": chosen or None, "cancelled": not bool(chosen)}

        raise HTTPException(
            status_code=501,
            detail="Native file picker is currently implemented for Windows.",
        )

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, x_veil_token: str | None = Header(default=None)):
        _check_token(x_veil_token)
        info = job_registry.get_job(job_id)
        if not info:
            raise HTTPException(status_code=404, detail="Job not found")
        return info

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, x_veil_token: str | None = Header(default=None)):
        _check_token(x_veil_token)
        state = job_registry.cancel_job(job_id)
        if not state:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job_id": state.job_id, "status": state.status, "cancelled": True}

    @app.post("/api/media/ingest", response_model=MediaItem)
    def ingest_media(
        req: MediaIngestRequest,
        x_veil_token: str | None = Header(default=None),
    ) -> MediaItem:
        _check_token(x_veil_token)
        vid_path = _validate_local_file_path(req.file_path)
        try:
            probe = probe_media(vid_path)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Malformed or unreadable media: {exc}") from exc

        sub_path: str | None = None
        if req.subtitle_path:
            sp = _validate_local_file_path(req.subtitle_path)
            sub_path = str(sp)
        else:
            for ext in (".srt", ".vtt", ".ass"):
                candidate = vid_path.with_suffix(ext)
                if candidate.exists() and candidate.is_file():
                    sub_path = str(candidate)
                    break

        existing = database.find_media_by_fingerprint(probe.fingerprint)
        if existing:
            if sub_path and existing.subtitle_path != sub_path:
                updated = database.update_media_subtitle(existing.id, sub_path)
                if updated:
                    existing = updated
            if req.detect_scenes and not existing.scene_boundaries:
                scenes = detect_scene_boundaries(probe.file_path)
                database.update_media_scenes(existing.id, scenes)
                existing.scene_boundaries = scenes
            return existing

        scenes = detect_scene_boundaries(probe.file_path) if req.detect_scenes else []
        item = MediaItem(
            id=str(uuid.uuid4()),
            file_path=probe.file_path,
            filename=probe.filename,
            fingerprint=probe.fingerprint,
            file_size_bytes=probe.file_size_bytes,
            duration_s=probe.duration_s,
            width=probe.width,
            height=probe.height,
            fps=probe.fps,
            video_codec=probe.video_codec,
            audio_codec=probe.audio_codec,
            has_audio=probe.has_audio,
            audio_stream_count=probe.audio_stream_count,
            audio_sample_rate=probe.audio_sample_rate,
            audio_channels=probe.audio_channels,
            browser_compatible=probe.browser_compatible,
            embedded_subtitle_count=len(probe.embedded_subtitles),
            subtitle_path=sub_path,
            scene_boundaries=scenes,
            created_at=utc_now(),
        )
        return database.upsert_media(item)

    @app.get("/api/media", response_model=list[MediaItem])
    def list_media(x_veil_token: str | None = Header(default=None)) -> list[MediaItem]:
        _check_token(x_veil_token)
        return database.list_media()

    @app.delete("/api/media/{media_id}")
    def delete_media_item(
        media_id: str,
        x_veil_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_veil_token)
        ok = database.delete_media(media_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Media item not found")
        return {"deleted": True, "media_id": media_id}

    @app.post("/api/media/batch-delete")
    def batch_delete_media(
        payload: BatchDeleteMediaRequest,
        x_veil_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_veil_token)
        ids = [str(x) for x in payload.media_ids if x]
        count = database.delete_media_batch(ids)
        return {"deleted_count": count}

    @app.post("/api/media/clear-all")
    def clear_all_media_items(
        x_veil_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_veil_token)
        count = database.clear_all_media()
        return {"deleted_count": count}

    @app.post("/api/media/prune-missing")
    def prune_missing_media(
        x_veil_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_veil_token)
        missing_ids = [m.id for m in database.list_media() if not Path(m.file_path).exists()]
        count = database.delete_media_batch(missing_ids)
        return {"deleted_count": count, "pruned_ids": missing_ids}

    @app.delete("/api/events/{event_id}")
    def delete_single_event(
        event_id: str,
        x_veil_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_veil_token)
        ok = database.delete_event(event_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Event not found")
        return {"deleted": True, "event_id": event_id}

    @app.get("/api/media/{media_id}", response_model=MediaItem)
    def get_media(media_id: str, x_veil_token: str | None = Header(default=None)) -> MediaItem:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        return item

    @app.get("/api/media/{media_id}/coverage", response_model=CoverageReport)
    def get_coverage(media_id: str, x_veil_token: str | None = Header(default=None)) -> CoverageReport:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        runs = database.list_runs_for_media(media_id)
        events = database.list_events(media_id)
        return compute_coverage_report(item, runs, events)

    @app.post("/api/media/{media_id}/screen-frame")
    def screen_frame_endpoint(
        media_id: str,
        t: float = Query(default=0.0, ge=0.0),
        policy_id: str = Query(default="default"),
        x_veil_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Exact presentation-timestamp single-frame screening before display."""
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        if not Path(item.file_path).exists():
            raise HTTPException(status_code=404, detail="Source media file not found on disk")
        policy = database.get_policy(policy_id) or database.get_policy("default")
        assert policy is not None
        return screen_frame_at_pts(item, timestamp_s=t, policy=policy)

    @app.post("/api/media/{media_id}/screen-first-frame")
    def screen_first_frame(
        media_id: str,
        policy_id: str = Query(default="default"),
        x_veil_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Backwards-compatible alias for screening frame 0 at t=0.0s."""
        return screen_frame_endpoint(media_id=media_id, t=0.0, policy_id=policy_id, x_veil_token=x_veil_token)

    @app.post("/api/media/{media_id}/lookahead")
    def start_progressive_lookahead(
        media_id: str,
        req: LookaheadRequest,
        x_veil_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        if not Path(item.file_path).exists():
            raise HTTPException(status_code=404, detail="Source media file not found on disk")
        return progressive_manager.schedule_lookahead(
            database,
            item,
            position_s=req.position_s,
            window_s=req.window_s,
            continue_background=req.continue_background,
            sample_fps=req.sample_fps,
            wait_first_chunk=req.wait_first_chunk,
        )

    @app.get("/api/media/{media_id}/lookahead-status")
    def get_progressive_lookahead_status(
        media_id: str,
        t: float = Query(default=0.0, ge=0.0),
        buffer_s: float = Query(default=4.0, ge=0.5, le=30.0),
        x_veil_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        return progressive_manager.get_status(database, item, position_s=t, buffer_s=buffer_s)

    @app.post("/api/media/{media_id}/lookahead/cancel")
    def cancel_progressive_lookahead(
        media_id: str,
        x_veil_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_token(x_veil_token)
        progressive_manager.cancel_for_media(media_id)
        return {"cancelled": True, "media_id": media_id}

    @app.get("/api/media/{media_id}/preview")
    def get_preview(
        media_id: str,
        t: float = Query(default=0.0, ge=0.0),
        safe: bool = Query(default=True),
        event_id: str | None = Query(default=None),
        x_veil_token: str | None = Header(default=None),
    ) -> Response:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        if not Path(item.file_path).exists():
            raise HTTPException(status_code=404, detail="Source media file not found on disk")

        boxes = None
        if event_id:
            ev = database.get_event(event_id)
            if ev and ev.tracked_regions:
                closest = min(ev.tracked_regions, key=lambda b: abs(b.timestamp_s - t))
                boxes = [closest]

        try:
            jpg = extract_preview_frame(
                item.file_path,
                timestamp_s=t,
                safe=safe,
                boxes=boxes,
                orig_width=item.width,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return Response(content=jpg, media_type="image/jpeg")

    def _serve_range_file(file_path: Path, request: Request, media_type: str):
        file_size = file_path.stat().st_size
        range_header = request.headers.get("range")
        if not range_header or not range_header.startswith("bytes="):
            return FileResponse(str(file_path), media_type=media_type)

        byte_range = range_header.replace("bytes=", "").split(",")[0].strip()
        start_str, _, end_str = byte_range.partition("-")
        r_start = int(start_str) if start_str else 0
        r_end = int(end_str) if end_str else min(r_start + 1024 * 1024 - 1, file_size - 1)
        r_start = max(0, min(r_start, file_size - 1))
        r_end = max(r_start, min(r_end, file_size - 1))
        chunk_len = r_end - r_start + 1

        def _iter_file():
            with file_path.open("rb") as f:
                f.seek(r_start)
                remaining = chunk_len
                while remaining > 0:
                    data = f.read(min(65536, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        return StreamingResponse(
            _iter_file(),
            status_code=206,
            media_type=media_type,
            headers={
                "Content-Range": f"bytes {r_start}-{r_end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(chunk_len),
            },
        )

    @app.get("/api/media/{media_id}/filtered-status")
    def filtered_status(
        media_id: str,
        policy_id: str = Query(default="default"),
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        policy = database.get_policy(policy_id)
        if not policy:
            raise HTTPException(status_code=404, detail="Policy not found")
        events = database.list_events(media_id)
        runs = database.list_runs_for_media(media_id)
        manifest = compile_edit_manifest(item, events, policy, runs=runs)
        cached_path, mhash = get_cached_filtered_path(item, manifest)
        ready = cached_path.exists() and cached_path.stat().st_size > 1024
        return {
            "ready": ready,
            "manifest_hash": mhash,
            "size_bytes": cached_path.stat().st_size if ready else 0,
            "unanalyzed_count": len(manifest.unanalyzed_intervals),
        }

    @app.post("/api/media/{media_id}/prepare-filtered")
    def prepare_filtered(
        media_id: str,
        policy_id: str = Query(default="default"),
        job_id: str | None = Query(default=None),
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        policy = database.get_policy(policy_id)
        if not policy:
            raise HTTPException(status_code=404, detail="Policy not found")
        events = database.list_events(media_id)
        runs = database.list_runs_for_media(media_id)
        manifest = compile_edit_manifest(item, events, policy, runs=runs)
        job = job_registry.start_job("strict_cache", job_id=job_id, stage="Rendering strict filtered playback copy…")
        try:
            res = prepare_cached_filtered_media(item, manifest, cancel_event=job.cancel_event)
            job_registry.finish_job(job.job_id, "completed")
            return res
        except Exception as exc:
            status = "cancelled" if job.cancel_event.is_set() else "failed"
            job_registry.finish_job(job.job_id, status, str(exc))
            raise HTTPException(status_code=499 if status == "cancelled" else 500, detail=str(exc)) from exc

    @app.get("/api/media/{media_id}/filtered-stream")
    def stream_filtered_media(
        media_id: str,
        request: Request,
        policy_id: str = Query(default="default"),
        x_veil_token: str | None = Header(default=None),
    ):
        """Stream a pre-rendered, cached filtered MP4 (Strict Viewing Mode)."""
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        policy = database.get_policy(policy_id)
        if not policy:
            raise HTTPException(status_code=404, detail="Policy not found")
        events = database.list_events(media_id)
        runs = database.list_runs_for_media(media_id)
        manifest = compile_edit_manifest(item, events, policy, runs=runs)
        cached_path, _ = get_cached_filtered_path(item, manifest)
        if not cached_path.exists():
            raise HTTPException(status_code=423, detail="Strict filtered copy not prepared (fail-closed)")
        return _serve_range_file(cached_path, request, "video/mp4")

    @app.get("/api/media/{media_id}/strict-segment/{seg_idx}")
    def stream_strict_segment(
        media_id: str,
        seg_idx: int,
        request: Request,
        policy_id: str = Query(default="default"),
        segment_duration_s: float = Query(default=15.0, ge=5.0, le=60.0),
        x_veil_token: str | None = Header(default=None),
    ):
        """
        Fail-closed segmented strict playback: renders/serves a single filtered chunk
        and prefetches seg_idx+1 in the background. Never falls back to unfiltered media.
        """
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        policy = database.get_policy(policy_id)
        if not policy:
            raise HTTPException(status_code=404, detail="Policy not found")
        events = database.list_events(media_id)
        runs = database.list_runs_for_media(media_id)
        manifest = compile_edit_manifest(item, events, policy, runs=runs)
        try:
            info = prepare_strict_segment(item, manifest, seg_idx, segment_duration_s=segment_duration_s)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=423, detail=f"Strict segment unavailable (fail-closed): {exc}") from exc

        if not info.get("ready") or not info.get("file_path"):
            raise HTTPException(status_code=204, detail="Entire segment skipped by policy")

        prefetch_strict_segment_async(item, manifest, seg_idx + 1, segment_duration_s=segment_duration_s)
        return _serve_range_file(Path(info["file_path"]), request, "video/mp4")

    @app.get("/api/media/{media_id}/stream")
    def stream_media(
        media_id: str,
        request: Request,
        start: float = Query(default=0.0, ge=0.0),
        audio_stream: int = Query(default=0, ge=0),
        x_veil_token: str | None = Header(default=None),
    ):
        """
        Local-only streaming for Watch & Studio playback:
          - Browser-native MP4/WebM (8-bit H.264/VP9 + AAC/Opus): zero-copy HTTP 206 Range streaming.
          - MKV / 10-bit HEVC / EAC3 (DDP5.1) / DTS: on-the-fly fragmented MP4 live transcode
            starting at ?start=<seconds>&audio_stream=<idx> so Chromium plays video + stereo audio immediately.
        """
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        file_path = Path(item.file_path)
        if not file_path.exists() or not file_path.is_file():
            raise HTTPException(status_code=404, detail="Media file missing on disk")

        if not item.browser_compatible:
            a_idx = min(audio_stream, max(0, item.audio_stream_count - 1)) if item.has_audio else 0
            cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                f"{max(0.0, start):.3f}",
                "-i",
                str(file_path),
                "-map",
                "0:v:0",
                "-map",
                f"0:a:{a_idx}?",
                "-vf",
                "scale='min(1280,iw)':-2",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-crf",
                "24",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ac",
                "2",
                "-b:a",
                "128k",
                "-movflags",
                "frag_keyframe+empty_moov+default_base_moof",
                "-f",
                "mp4",
                "pipe:1",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            assert proc.stdout is not None

            def _iter_live_mp4():
                try:
                    while True:
                        chunk = proc.stdout.read(65536)
                        if not chunk:
                            break
                        yield chunk
                finally:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            proc.kill()

            return StreamingResponse(_iter_live_mp4(), media_type="video/mp4")

        file_size = file_path.stat().st_size
        range_header = request.headers.get("range")
        ext = file_path.suffix.lower()
        media_type = (
            "video/mp4"
            if ext in (".mp4", ".m4v")
            else "video/webm"
            if ext == ".webm"
            else "application/octet-stream"
        )

        if not range_header or not range_header.startswith("bytes="):
            return FileResponse(str(file_path), media_type=media_type)

        byte_range = range_header.replace("bytes=", "").split(",")[0].strip()
        start_str, _, end_str = byte_range.partition("-")
        r_start = int(start_str) if start_str else 0
        r_end = int(end_str) if end_str else min(r_start + 1024 * 1024 - 1, file_size - 1)
        r_start = max(0, min(r_start, file_size - 1))
        r_end = max(r_start, min(r_end, file_size - 1))
        chunk_len = r_end - r_start + 1

        def _iter_file():
            with file_path.open("rb") as f:
                f.seek(r_start)
                remaining = chunk_len
                while remaining > 0:
                    data = f.read(min(65536, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        return StreamingResponse(
            _iter_file(),
            status_code=206,
            media_type=media_type,
            headers={
                "Content-Range": f"bytes {r_start}-{r_end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(chunk_len),
            },
        )

    @app.post("/api/media/{media_id}/analyze")
    def analyze_media(
        media_id: str,
        req: AnalysisRequest,
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")

        progressive_manager.cancel_for_media(media_id)
        job = job_registry.start_job("analysis", job_id=req.job_id, stage="Preparing media", total_duration_s=item.duration_s)
        try:
            use_shared = len(req.detector_ids) >= 2 and "synthetic_marker" not in req.detector_ids
            runner_fn = run_shared_visual_and_parallel_audio if use_shared else run_analysis
            runs, events = runner_fn(
                database,
                item,
                req,
                cancel_event=job.cancel_event,
                job_id=job.job_id,
            )
            status = "cancelled" if job.cancel_event.is_set() else "completed"
            all_cached = bool(runs) and all(r.cached for r in runs)
            cache_status = "cached" if all_cached else ("partial" if status == "cancelled" else "fresh")
            job_registry.finish_job(job.job_id, status, cache_status=cache_status)
        except KeyError as exc:
            job_registry.finish_job(job.job_id, "failed", str(exc))
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            job_registry.finish_job(job.job_id, "failed", str(exc))
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        all_runs = database.list_runs_for_media(media_id)
        coverage = compute_coverage_report(item, all_runs, events)
        return {
            "job_id": job.job_id,
            "cache_status": cache_status,
            "runs": [r.model_dump() for r in runs],
            "events": [e.model_dump() for e in events],
            "coverage": coverage.model_dump(),
        }

    @app.get("/api/media/{media_id}/runs")
    def list_runs(media_id: str, x_veil_token: str | None = Header(default=None)):
        _check_token(x_veil_token)
        return {"runs": [r.model_dump() for r in database.list_runs_for_media(media_id)]}

    @app.get("/api/media/{media_id}/events", response_model=list[EventRecord])
    def list_events(media_id: str, x_veil_token: str | None = Header(default=None)) -> list[EventRecord]:
        _check_token(x_veil_token)
        return database.list_events(media_id)

    @app.patch("/api/events/{event_id}", response_model=EventRecord)
    def patch_event(
        event_id: str,
        req: EventUpdateRequest,
        x_veil_token: str | None = Header(default=None),
    ) -> EventRecord:
        _check_token(x_veil_token)
        try:
            updated = database.update_event(
                event_id=event_id,
                review_status=req.review_status,
                start_s=req.start_s,
                end_s=req.end_s,
                category=req.category,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail="Event not found")
        return updated

    @app.post("/api/events/batch")
    def batch_events(
        payload: dict,
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        ids = payload.get("event_ids") or []
        status_raw = payload.get("review_status")
        try:
            from veil.models import ReviewStatus
            status = ReviewStatus(status_raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid review_status") from exc
        updated = database.batch_update_events(ids, status)
        return {"updated": updated}

    @app.get("/api/policies", response_model=list[PolicyRecord])
    def list_policies(x_veil_token: str | None = Header(default=None)) -> list[PolicyRecord]:
        _check_token(x_veil_token)
        return database.list_policies()

    @app.post("/api/policies", response_model=PolicyRecord)
    def create_policy(
        req: PolicyCreateRequest,
        x_veil_token: str | None = Header(default=None),
    ) -> PolicyRecord:
        _check_token(x_veil_token)
        clean_name = req.name.strip()
        if not clean_name:
            raise HTTPException(status_code=400, detail="Profile name cannot be empty")
        existing_all = database.list_policies()
        if any(p.name.strip().lower() == clean_name.lower() for p in existing_all):
            raise HTTPException(status_code=409, detail=f"A profile named '{clean_name}' already exists")
        src = database.get_policy(req.clone_from_id or "default") or database.get_policy("default")
        assert src is not None
        slug = "".join(ch if ch.isalnum() else "_" for ch in clean_name.lower()).strip("_") or "profile"
        pid = slug
        if database.get_policy(pid):
            pid = f"{slug}_{uuid.uuid4().hex[:6]}"
        pol = PolicyRecord(id=pid, name=clean_name, rules=src.rules, updated_at=utc_now(), is_builtin=False)
        return database.save_policy(pol)

    @app.patch("/api/policies/{policy_id}", response_model=PolicyRecord)
    def rename_policy(
        policy_id: str,
        req: PolicyRenameRequest,
        x_veil_token: str | None = Header(default=None),
    ) -> PolicyRecord:
        _check_token(x_veil_token)
        existing = database.get_policy(policy_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Profile not found")
        if existing.is_builtin:
            raise HTTPException(status_code=400, detail="Built-in presets cannot be renamed; duplicate it instead")
        clean_name = req.name.strip()
        if not clean_name:
            raise HTTPException(status_code=400, detail="Profile name cannot be empty")
        if any(p.id != policy_id and p.name.strip().lower() == clean_name.lower() for p in database.list_policies()):
            raise HTTPException(status_code=409, detail=f"A profile named '{clean_name}' already exists")
        existing.name = clean_name
        existing.updated_at = utc_now()
        return database.save_policy(existing)

    @app.post("/api/policies/{policy_id}/duplicate", response_model=PolicyRecord)
    def duplicate_policy(
        policy_id: str,
        req: PolicyRenameRequest | None = None,
        x_veil_token: str | None = Header(default=None),
    ) -> PolicyRecord:
        _check_token(x_veil_token)
        src = database.get_policy(policy_id)
        if not src:
            raise HTTPException(status_code=404, detail="Source profile not found")
        existing_names = {p.name.strip().lower() for p in database.list_policies()}
        base_name = (req.name.strip() if (req and req.name.strip()) else f"{src.name} Copy")
        candidate = base_name
        n = 2
        while candidate.lower() in existing_names:
            candidate = f"{base_name} {n}"
            n += 1
        pid = f"{policy_id}_copy_{uuid.uuid4().hex[:5]}"
        pol = PolicyRecord(id=pid, name=candidate, rules=src.rules, updated_at=utc_now(), is_builtin=False)
        return database.save_policy(pol)

    @app.delete("/api/policies/{policy_id}")
    def delete_policy(
        policy_id: str,
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        try:
            ok = database.delete_policy(policy_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="Profile not found")
        return {"deleted": True, "policy_id": policy_id}

    @app.post("/api/policies/{policy_id}/reset", response_model=PolicyRecord)
    def reset_policy(
        policy_id: str,
        x_veil_token: str | None = Header(default=None),
    ) -> PolicyRecord:
        _check_token(x_veil_token)
        try:
            return database.reset_builtin_policy(policy_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/policies/{policy_id}", response_model=PolicyRecord)
    def update_policy(
        policy_id: str,
        req: PolicyUpdateRequest,
        x_veil_token: str | None = Header(default=None),
    ) -> PolicyRecord:
        _check_token(x_veil_token)
        existing = database.get_policy(policy_id)
        name = (req.name or (existing.name if existing else policy_id)).strip()
        if not name:
            raise HTTPException(status_code=400, detail="Profile name cannot be empty")
        policy = PolicyRecord(
            id=policy_id,
            name=name,
            rules=req.rules,
            updated_at=utc_now(),
            is_builtin=existing.is_builtin if existing else False,
            conservative_scene_protection=(
                req.conservative_scene_protection
                if req.conservative_scene_protection is not None
                else (existing.conservative_scene_protection if existing else False)
            ),
        )
        return database.save_policy(policy)

    waveform_cache: dict[tuple[str, int], dict] = {}

    @app.get("/api/media/{media_id}/waveform")
    def get_media_waveform(
        media_id: str,
        bins: int = Query(default=180, ge=32, le=600),
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        if not item.has_audio:
            return {"has_audio": False, "peaks": []}

        cache_key = (item.id, bins)
        if cache_key in waveform_cache:
            return waveform_cache[cache_key]

        import numpy as np

        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                item.file_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "2000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        raw = proc.stdout
        if not raw or len(raw) < 4:
            res = {"has_audio": False, "peaks": []}
            waveform_cache[cache_key] = res
            return res

        samples = np.frombuffer(raw[: len(raw) - (len(raw) % 2)], dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            res = {"has_audio": False, "peaks": []}
            waveform_cache[cache_key] = res
            return res

        chunks = np.array_split(np.abs(samples), bins)
        raw_peaks = np.array([float(c.max()) if c.size else 0.0 for c in chunks], dtype=np.float32)
        max_val = float(raw_peaks.max())
        norm = (raw_peaks / max_val) if max_val > 1e-6 else raw_peaks
        peaks = [round(float(v), 3) for v in norm]
        res = {"has_audio": True, "peaks": peaks}
        waveform_cache[cache_key] = res
        return res

    @app.get("/api/media/{media_id}/subtitles")
    def get_media_subtitles(
        media_id: str,
        policy_id: str = Query(default="default"),
        x_veil_token: str | None = Header(default=None),
    ) -> dict:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        if not item.subtitle_path or not Path(item.subtitle_path).exists():
            return {"has_subtitles": False, "cues": []}

        import pysubs2

        policy = database.get_policy(policy_id)
        events = database.list_events(media_id)
        runs = database.list_runs_for_media(media_id)
        manifest = compile_edit_manifest(item, events, policy, runs=runs) if policy else None
        sub_ops = manifest.subtitle_ops if manifest else []

        subs = pysubs2.load(item.subtitle_path)
        cues = []
        for line in subs:
            start_s = round(line.start / 1000.0, 3)
            end_s = round(line.end / 1000.0, 3)
            text = line.plaintext.strip()
            if not text:
                continue
            redacted = False
            for op in sub_ops:
                if start_s <= op.end_s and end_s >= op.start_s:
                    text = op.replacement_text
                    redacted = True
                    break
            cues.append({"start_s": start_s, "end_s": end_s, "text": text, "redacted": redacted})
        return {"has_subtitles": True, "cues": cues}

    @app.get("/api/media/{media_id}/manifest", response_model=EditManifest)
    def get_manifest(
        media_id: str,
        policy_id: str = Query(default="default"),
        x_veil_token: str | None = Header(default=None),
    ) -> EditManifest:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        policy = database.get_policy(policy_id)
        if not policy:
            raise HTTPException(status_code=404, detail="Policy not found")
        events = database.list_events(media_id)
        runs = database.list_runs_for_media(media_id)
        return compile_edit_manifest(item, events, policy, runs=runs)

    @app.post("/api/media/{media_id}/export", response_model=ExportResult)
    def export_media(
        media_id: str,
        req: ExportRequest,
        x_veil_token: str | None = Header(default=None),
    ) -> ExportResult:
        _check_token(x_veil_token)
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        policy = database.get_policy(req.policy_id)
        if not policy:
            raise HTTPException(status_code=404, detail="Policy not found")
        events = database.list_events(media_id)
        runs = database.list_runs_for_media(media_id)
        manifest = compile_edit_manifest(item, events, policy, runs=runs)

        job = job_registry.start_job("export", job_id=req.job_id)
        try:
            res = render_filtered_export(
                media=item,
                manifest=manifest,
                output_filename=req.output_filename,
                prefer_nvenc=req.prefer_nvenc,
                cancel_event=job.cancel_event,
            )
            job_registry.finish_job(job.job_id, "completed")
            return res
        except ValueError as exc:
            job_registry.finish_job(job.job_id, "failed", str(exc))
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            status = "cancelled" if job.cancel_event.is_set() else "failed"
            job_registry.finish_job(job.job_id, status, str(exc))
            raise HTTPException(status_code=499 if status == "cancelled" else 500, detail=str(exc)) from exc

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("veil.main:app", host=API_HOST, port=API_PORT, reload=False)
