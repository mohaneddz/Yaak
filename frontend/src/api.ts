import type {
  AnalysisRunRecord,
  DetectorInfo,
  EditManifest,
  EventRecord,
  ExportResult,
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
  listDetectors: () => apiFetch<{ detectors: DetectorInfo[] }>("/api/detectors"),
  listMedia: () => apiFetch<MediaItem[]>("/api/media"),
  ingestMedia: (file_path: string, subtitle_path?: string) =>
    apiFetch<MediaItem>("/api/media/ingest", {
      method: "POST",
      body: JSON.stringify({
        file_path,
        subtitle_path: subtitle_path?.trim() || null,
        detect_scenes: true,
      }),
    }),
  analyzeMedia: (
    mediaId: string,
    payload: {
      detector_ids: string[];
      sample_fps: number;
      min_confidence: number;
      max_gap_s: number;
      pad_s: number;
      respect_scene_boundaries: boolean;
      force_rerun: boolean;
    },
  ) =>
    apiFetch<{ runs: AnalysisRunRecord[]; events: EventRecord[] }>(
      `/api/media/${mediaId}/analyze`,
      { method: "POST", body: JSON.stringify(payload) },
    ),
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
  exportMedia: (mediaId: string, policyId = "default") =>
    apiFetch<ExportResult>(`/api/media/${mediaId}/export`, {
      method: "POST",
      body: JSON.stringify({ policy_id: policyId }),
    }),
  previewUrl: (mediaId: string, timestampS: number, safe: boolean, eventId?: string) => {
    const params = new URLSearchParams({
      t: timestampS.toFixed(3),
      safe: safe ? "true" : "false",
    });
    if (eventId) params.set("event_id", eventId);
    return `/api/media/${mediaId}/preview?${params.toString()}`;
  },
};
