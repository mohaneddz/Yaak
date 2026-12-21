from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field


@dataclass
class JobState:
    job_id: str
    kind: str  # analysis | export | lookahead
    status: str = "running"  # running | cancelling | completed | cancelled | failed
    cancel_event: threading.Event = field(default_factory=threading.Event)
    started_at: float = field(default_factory=time.perf_counter)
    stage: str = "Preparing media"
    processed_frames: int = 0
    total_frames_est: int = 0
    analyzed_duration_s: float = 0.0
    total_duration_s: float = 0.0
    progress_pct: float = 0.0
    indeterminate: bool = True
    cache_status: str = "fresh"  # fresh | cached | partial | completed
    detail: str = ""


class JobRegistry:
    """Thread-safe registry of active analysis/export/lookahead jobs with real instrumented telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}

    def start_job(
        self,
        kind: str,
        job_id: str | None = None,
        stage: str = "Preparing media",
        total_duration_s: float = 0.0,
        indeterminate: bool = True,
    ) -> JobState:
        jid = job_id or str(uuid.uuid4())
        state = JobState(
            job_id=jid,
            kind=kind,
            stage=stage,
            total_duration_s=round(max(0.0, total_duration_s), 2),
            indeterminate=indeterminate,
        )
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
        analyzed_duration_s: float | None = None,
        total_duration_s: float | None = None,
        progress_pct: float | None = None,
        indeterminate: bool | None = None,
        cache_status: str | None = None,
        detail: str | None = None,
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
            if analyzed_duration_s is not None:
                state.analyzed_duration_s = round(max(0.0, analyzed_duration_s), 2)
            if total_duration_s is not None:
                state.total_duration_s = round(max(0.0, total_duration_s), 2)
            if cache_status is not None:
                state.cache_status = cache_status
            if detail is not None:
                state.detail = detail

            if indeterminate is not None:
                state.indeterminate = indeterminate
            elif (
                (total_frames_est is not None and total_frames_est > 0)
                or (processed_frames is not None and processed_frames > 0)
                or (progress_pct is not None)
            ):
                state.indeterminate = False

            if progress_pct is not None:
                state.progress_pct = round(max(0.0, min(100.0, progress_pct)), 1)
            elif state.total_frames_est > 0:
                state.progress_pct = round(
                    min(99.5, (state.processed_frames / float(state.total_frames_est)) * 100.0), 1
                )
            elif state.total_duration_s > 0.1 and state.analyzed_duration_s > 0.0:
                state.progress_pct = round(
                    min(99.5, (state.analyzed_duration_s / state.total_duration_s) * 100.0), 1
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

    def finish_job(
        self,
        job_id: str,
        status: str,
        detail: str = "",
        cache_status: str | None = None,
    ) -> None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is not None:
                state.status = status
                state.detail = detail
                state.indeterminate = False
                if cache_status is not None:
                    state.cache_status = cache_status
                if status == "completed":
                    state.progress_pct = 100.0
                    if state.total_duration_s > 0:
                        state.analyzed_duration_s = state.total_duration_s

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return None
            elapsed_s = max(0.001, time.perf_counter() - state.started_at)
            # Only report ETA once genuinely measurable (never fabricate early!)
            eta_s: float | None = None
            if (
                state.status == "running"
                and not state.indeterminate
                and elapsed_s >= 1.5
                and state.progress_pct >= 3.0
            ):
                eta_s = round(elapsed_s * ((100.0 - state.progress_pct) / state.progress_pct), 1)

            realtime_factor: float | None = None
            if not state.indeterminate and elapsed_s >= 0.4 and state.analyzed_duration_s >= 0.2:
                realtime_factor = round(state.analyzed_duration_s / elapsed_s, 2)

            return {
                "job_id": state.job_id,
                "kind": state.kind,
                "status": state.status,
                "stage": state.stage,
                "processed_frames": state.processed_frames,
                "total_frames_est": state.total_frames_est,
                "analyzed_duration_s": state.analyzed_duration_s,
                "total_duration_s": state.total_duration_s,
                "progress_pct": state.progress_pct,
                "indeterminate": state.indeterminate,
                "realtime_factor": realtime_factor,
                "elapsed_s": round(elapsed_s, 1),
                "eta_s": eta_s,
                "cache_status": state.cache_status,
                "cancelled": state.cancel_event.is_set(),
                "detail": state.detail,
            }


job_registry = JobRegistry()
