from __future__ import annotations

import uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from veil import __version__
from veil.config import API_HOST, API_PORT, ensure_dirs
from veil.db import Database, utc_now
from veil.detectors.registry import list_all_detectors
from veil.detectors.scene_detect import detect_scene_boundaries
from veil.export.renderer import render_filtered_export
from veil.media.probe import probe_media
from veil.media.thumbnails import extract_preview_frame
from veil.models import (
    AnalysisRequest,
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
from veil.policy.manifest import compile_edit_manifest
from veil.processing.runner import run_analysis


def create_app(db: Database | None = None) -> FastAPI:
    ensure_dirs()
    database = db or Database()

    app = FastAPI(
        title="Veil Local API",
        version=__version__,
        description="Local-first, loopback-only API for Veil AI media filtering.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "tauri://localhost",
            "http://tauri.localhost",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "bind_host": API_HOST,
            "bind_port": API_PORT,
            "local_only": True,
        }

    @app.get("/api/detectors")
    def get_detectors():
        return {"detectors": [d.model_dump() for d in list_all_detectors()]}

    @app.post("/api/media/ingest", response_model=MediaItem)
    def ingest_media(req: MediaIngestRequest) -> MediaItem:
        try:
            probe = probe_media(req.file_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        sub_path: str | None = None
        if req.subtitle_path:
            sp = Path(req.subtitle_path).resolve()
            if not sp.exists():
                raise HTTPException(status_code=404, detail=f"Subtitle file not found: {sp}")
            sub_path = str(sp)
        else:
            # Auto-discover matching .srt or .vtt alongside the video if present
            vid = Path(probe.file_path)
            for ext in (".srt", ".vtt", ".ass"):
                candidate = vid.with_suffix(ext)
                if candidate.exists():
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
            audio_sample_rate=probe.audio_sample_rate,
            audio_channels=probe.audio_channels,
            subtitle_path=sub_path,
            scene_boundaries=scenes,
            created_at=utc_now(),
        )
        return database.upsert_media(item)

    @app.get("/api/media", response_model=list[MediaItem])
    def list_media() -> list[MediaItem]:
        return database.list_media()

    @app.get("/api/media/{media_id}", response_model=MediaItem)
    def get_media(media_id: str) -> MediaItem:
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        return item

    @app.get("/api/media/{media_id}/preview")
    def get_preview(
        media_id: str,
        t: float = Query(default=0.0, ge=0.0),
        safe: bool = Query(default=True),
        event_id: str | None = Query(default=None),
    ) -> Response:
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")

        boxes = None
        if event_id:
            ev = database.get_event(event_id)
            if ev and ev.tracked_regions:
                closest = min(ev.tracked_regions, key=lambda b: abs(b.timestamp_s - t))
                boxes = [closest]

        try:
            jpg = extract_preview_frame(item.file_path, timestamp_s=t, safe=safe, boxes=boxes)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return Response(content=jpg, media_type="image/jpeg")

    @app.post("/api/media/{media_id}/analyze")
    def analyze_media(media_id: str, req: AnalysisRequest) -> dict:
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        try:
            runs, events = run_analysis(database, item, req)
        except KeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "runs": [r.model_dump() for r in runs],
            "events": [e.model_dump() for e in events],
        }

    @app.get("/api/media/{media_id}/runs")
    def list_runs(media_id: str):
        return {"runs": [r.model_dump() for r in database.list_runs_for_media(media_id)]}

    @app.get("/api/media/{media_id}/events", response_model=list[EventRecord])
    def list_events(media_id: str) -> list[EventRecord]:
        return database.list_events(media_id)

    @app.patch("/api/events/{event_id}", response_model=EventRecord)
    def patch_event(event_id: str, req: EventUpdateRequest) -> EventRecord:
        updated = database.update_event(
            event_id=event_id,
            review_status=req.review_status,
            start_s=req.start_s,
            end_s=req.end_s,
            category=req.category,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Event not found")
        return updated

    @app.get("/api/policies", response_model=list[PolicyRecord])
    def list_policies() -> list[PolicyRecord]:
        return database.list_policies()

    @app.put("/api/policies/{policy_id}", response_model=PolicyRecord)
    def update_policy(policy_id: str, req: PolicyUpdateRequest) -> PolicyRecord:
        existing = database.get_policy(policy_id)
        name = req.name or (existing.name if existing else policy_id)
        policy = PolicyRecord(
            id=policy_id,
            name=name,
            rules=req.rules,
            updated_at=utc_now(),
        )
        return database.save_policy(policy)

    @app.get("/api/media/{media_id}/manifest", response_model=EditManifest)
    def get_manifest(media_id: str, policy_id: str = Query(default="default")) -> EditManifest:
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        policy = database.get_policy(policy_id)
        if not policy:
            raise HTTPException(status_code=404, detail="Policy not found")
        events = database.list_events(media_id)
        return compile_edit_manifest(item, events, policy)

    @app.post("/api/media/{media_id}/export", response_model=ExportResult)
    def export_media(media_id: str, req: ExportRequest) -> ExportResult:
        item = database.get_media(media_id)
        if not item:
            raise HTTPException(status_code=404, detail="Media item not found")
        policy = database.get_policy(req.policy_id)
        if not policy:
            raise HTTPException(status_code=404, detail="Policy not found")
        events = database.list_events(media_id)
        manifest = compile_edit_manifest(item, events, policy)
        try:
            return render_filtered_export(
                media=item,
                manifest=manifest,
                output_filename=req.output_filename,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("veil.main:app", host=API_HOST, port=API_PORT, reload=False)
