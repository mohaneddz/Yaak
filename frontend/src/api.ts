import type {
  AnalysisMode,
  AnalysisRunRecord,
  CoverageReport,
  DetectorInfo,
  EditManifest,
  EventRecord,
  ExportResult,
  JobStatus,
  MediaItem,
  PolicyRecord,
  PolicyRule,
  ReviewStatus,
} from "./types";

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<{ status: string; version: string; local_only: boolean }>("/api/health"),
  pickLocalFile: (kind: "video" | "subtitle") =>
    apiFetch<{ path: string | null; cancelled: boolean }>(
      `/api/system/pick-file?kind=${encodeURIComponent(kind)}`,
      { method: "POST" },
    ),
  listDetectors: () => apiFetch<{ detectors: DetectorInfo[] }>("/api/detectors"),
  listMedia: () => apiFetch<MediaItem[]>("/api/media"),
  ingestMedia: (file_path: string, subtitle_path?: string) =>
    apiFetch<MediaItem>("/api/media/ingest", {
      method: "POST",
      body: JSON.stringify({
        file_path,
        subtitle_path: subtitle_path?.trim() || null,
        detect_scenes: false,
      }),
    }),
  getCoverage: (mediaId: string) => apiFetch<CoverageReport>(`/api/media/${mediaId}/coverage`),
  getJob: (jobId: string) => apiFetch<JobStatus>(`/api/jobs/${jobId}`),
  cancelJob: (jobId: string) =>
    apiFetch<{ job_id: string; status: string; cancelled: boolean }>(`/api/jobs/${jobId}/cancel`, {
      method: "POST",
    }),
  analyzeMedia: (
    mediaId: string,
    payload: {
      detector_ids: string[];
      analysis_mode: AnalysisMode;
      sample_fps?: number;
      min_confidence: number;
      max_gap_s: number;
      pad_s: number;
      region_margin_pct: number;
      respect_scene_boundaries: boolean;
      force_rerun: boolean;
      job_id?: string;
    },
  ) =>
    apiFetch<{
      job_id: string;
      runs: AnalysisRunRecord[];
      events: EventRecord[];
      coverage: CoverageReport;
    }>(`/api/media/${mediaId}/analyze`, { method: "POST", body: JSON.stringify(payload) }),
  listEvents: (mediaId: string) => apiFetch<EventRecord[]>(`/api/media/${mediaId}/events`),
  updateEvent: (
    eventId: string,
    patch: { review_status?: ReviewStatus; start_s?: number; end_s?: number },
  ) =>
    apiFetch<EventRecord>(`/api/events/${eventId}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  listPolicies: () => apiFetch<PolicyRecord[]>("/api/policies"),
  savePolicy: (policyId: string, name: string, rules: Record<string, PolicyRule>) =>
    apiFetch<PolicyRecord>(`/api/policies/${policyId}`, {
      method: "PUT",
      body: JSON.stringify({ name, rules }),
    }),
  getManifest: (mediaId: string, policyId = "default") =>
    apiFetch<EditManifest>(`/api/media/${mediaId}/manifest?policy_id=${encodeURIComponent(policyId)}`),
  exportMedia: (mediaId: string, policyId = "default", jobId?: string) =>
    apiFetch<ExportResult>(`/api/media/${mediaId}/export`, {
      method: "POST",
      body: JSON.stringify({ policy_id: policyId, job_id: jobId }),
    }),
  previewUrl: (mediaId: string, timestampS: number, safe: boolean, eventId?: string) => {
    const params = new URLSearchParams({
      t: timestampS.toFixed(3),
      safe: safe ? "true" : "false",
    });
    if (eventId) params.set("event_id", eventId);
    return `/api/media/${mediaId}/preview?${params.toString()}`;
  },
  streamUrl: (mediaId: string, startS = 0, audioStream = 0) => {
    const params = new URLSearchParams();
    if (startS > 0.05) params.set("start", startS.toFixed(3));
    if (audioStream > 0) params.set("audio_stream", String(audioStream));
    const q = params.toString();
    return q ? `/api/media/${mediaId}/stream?${q}` : `/api/media/${mediaId}/stream`;
  },
};
