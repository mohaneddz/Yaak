from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field


@dataclass
class JobState:
    job_id: str
    kind: str  # analysis | export
    status: str = "running"  # running | cancelling | completed | cancelled | failed
    cancel_event: threading.Event = field(default_factory=threading.Event)
    started_at: float = field(default_factory=time.perf_counter)
    stage: str = "starting"
    processed_frames: int = 0
    total_frames_est: int = 0
    progress_pct: float = 0.0
    detail: str = ""


class JobRegistry:
    """Thread-safe registry of active analysis/export jobs with live progress and cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}

    def start_job(self, kind: str, job_id: str | None = None, stage: str = "starting") -> JobState:
        jid = job_id or str(uuid.uuid4())
        state = JobState(job_id=jid, kind=kind, stage=stage)
        with self._lock:
            self._jobs[jid] = state
        return state

    def update_progress(
        self,
        job_id: str | None,
        *,
        stage: str | None = None,
        processed_frames: int | None = None,
        total_frames_est: int | None = None,
        progress_pct: float | None = None,
    ) -> None:
        if not job_id:
            return
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return
            if stage is not None:
                state.stage = stage
            if processed_frames is not None:
                state.processed_frames = processed_frames
            if total_frames_est is not None:
                state.total_frames_est = total_frames_est
            if progress_pct is not None:
                state.progress_pct = round(max(0.0, min(100.0, progress_pct)), 1)
            elif state.total_frames_est > 0:
                state.progress_pct = round(
                    min(99.5, (state.processed_frames / float(state.total_frames_est)) * 100.0), 1
                )

    def cancel_job(self, job_id: str) -> JobState | None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return None
            state.cancel_event.set()
            if state.status == "running":
                state.status = "cancelling"
            return state

    def finish_job(self, job_id: str, status: str, detail: str = "") -> None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is not None:
                state.status = status
                state.detail = detail
                if status == "completed":
                    state.progress_pct = 100.0

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return None
            elapsed_s = max(0.001, time.perf_counter() - state.started_at)
            eta_s: float | None = None
            if state.status == "running" and state.progress_pct > 2.0:
                eta_s = round(elapsed_s * ((100.0 - state.progress_pct) / state.progress_pct), 1)
            return {
                "job_id": state.job_id,
                "kind": state.kind,
                "status": state.status,
                "stage": state.stage,
                "processed_frames": state.processed_frames,
                "total_frames_est": state.total_frames_est,
                "progress_pct": state.progress_pct,
                "elapsed_s": round(elapsed_s, 1),
                "eta_s": eta_s,
                "cancelled": state.cancel_event.is_set(),
                "detail": state.detail,
            }


job_registry = JobRegistry()
