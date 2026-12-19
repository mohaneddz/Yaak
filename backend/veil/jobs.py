from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field


@dataclass
class JobState:
    job_id: str
    kind: str  # analysis | export
    status: str = "running"  # running | completed | cancelled | failed
    cancel_event: threading.Event = field(default_factory=threading.Event)
    detail: str = ""


class JobRegistry:
    """Thread-safe registry of active analysis/export jobs supporting clean cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}

    def start_job(self, kind: str, job_id: str | None = None) -> JobState:
        jid = job_id or str(uuid.uuid4())
        state = JobState(job_id=jid, kind=kind)
        with self._lock:
            self._jobs[jid] = state
        return state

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

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            state = self._jobs.get(job_id)
            if state is None:
                return None
            return {
                "job_id": state.job_id,
                "kind": state.kind,
                "status": state.status,
                "cancelled": state.cancel_event.is_set(),
                "detail": state.detail,
            }


job_registry = JobRegistry()
