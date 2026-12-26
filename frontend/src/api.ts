import type {
  AnalysisMode,
  AnalysisRunRecord,
  AppSettings,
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
  SystemDiagnostics,
} from "./types";

function getApiOrigin(): string {
  // In Tauri desktop production build (tauri://localhost), talk directly to local loopback backend
  if (typeof window !== "undefined") {
    const injected = (window as unknown as { __VEIL_API_ORIGIN__?: string }).__VEIL_API_ORIGIN__;
    if (injected) return injected;
    if (
      window.location.protocol === "tauri:" ||
      window.location.hostname === "tauri.localhost" ||
      window.location.hostname.endsWith(".tauri.localhost")
    ) {
      return "http://127.0.0.1:8765";
    }
  }
  return "";
}

function apiUrl(path: string): string {
  return `${getApiOrigin()}${path}`;
}

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(url), {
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
  diagnostics: () => apiFetch<SystemDiagnostics>("/api/system/diagnostics"),
  cacheSummary: () =>
    apiFetch<{
      filtered_cache_bytes: number;
      thumbnails_bytes: number;
      subtitles_bytes: number;
      total_bytes: number;
      analysis_runs_count?: number;
    }>("/api/system/cache"),
  clearCache: () =>
    apiFetch<{ freed_bytes: number; total_bytes: number; analysis_runs_count?: number }>("/api/system/cache", {
      method: "DELETE",
    }),
  clearAnalysisCache: (mediaId?: string, preserveManual = true) => {
    const params = new URLSearchParams({ preserve_manual: preserveManual ? "true" : "false" });
    if (mediaId) params.set("media_id", mediaId);
    return apiFetch<{ deleted_runs: number; deleted_events: number; analysis_runs_count: number }>(
      `/api/system/analysis-cache?${params.toString()}`,
      { method: "DELETE" },
    );
  },
  getAppSettings: () => apiFetch<AppSettings>("/api/settings/app"),
  saveAppSettings: (patch: Partial<AppSettings>) =>
    apiFetch<AppSettings>("/api/settings/app", {
      method: "PUT",
      body: JSON.stringify(patch),
    }),
  getProfanitySettings: () =>
    apiFetch<{
      languages: string[];
      custom_terms: string[];
      allowed_terms: string[];
      builtin_counts?: Record<string, number>;
    }>("/api/settings/profanity"),
  getProfanityWords: (lang: string) =>
    apiFetch<{ language: string; count: number; words: string[] }>(
      `/api/settings/profanity/words?lang=${encodeURIComponent(lang)}`,
    ),
  saveProfanitySettings: (
    languages: string[],
    custom_terms: string[],
    allowed_terms: string[] = [],
  ) =>
    apiFetch<{
      languages: string[];
      custom_terms: string[];
      allowed_terms: string[];
      builtin_counts?: Record<string, number>;
    }>("/api/settings/profanity", {
      method: "PUT",
      body: JSON.stringify({ languages, custom_terms, allowed_terms }),
    }),
  freeMemory: (unloadModels = true) =>
    apiFetch<{ unloaded: string[]; vram_allocated_mb: number }>(
      `/api/system/free-memory?unload_models=${unloadModels ? "true" : "false"}`,
      { method: "POST" },
    ),
  batchReviewEvents: (event_ids: string[], review_status: ReviewStatus) =>
    apiFetch<{ updated: number }>("/api/events/batch", {
      method: "POST",
      body: JSON.stringify({ event_ids, review_status }),
    }),
  pickLocalFile: async (kind: "video" | "subtitle"): Promise<{ path: string | null; cancelled: boolean }> => {
    if (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window) {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const selected = await open({
        multiple: false,
        directory: false,
        title: kind === "video" ? "Select Video File" : "Select Subtitle File",
        filters:
          kind === "video"
            ? [{ name: "Video files", extensions: ["mp4", "mkv", "mov", "webm", "avi", "m4v"] }]
            : [{ name: "Subtitle files", extensions: ["srt", "vtt", "ass", "ssa"] }],
      });
      const chosen = typeof selected === "string" ? selected : Array.isArray(selected) ? selected[0] ?? null : null;
      return { path: chosen, cancelled: !chosen };
    }
    return apiFetch<{ path: string | null; cancelled: boolean }>(
      `/api/system/pick-file?kind=${encodeURIComponent(kind)}`,
      { method: "POST" },
    );
  },
  listDetectors: () => apiFetch<{ detectors: DetectorInfo[] }>("/api/detectors"),
  listMedia: () => apiFetch<MediaItem[]>("/api/media"),
  deleteMedia: (mediaId: string) =>
    apiFetch<{ deleted: boolean; media_id: string }>(`/api/media/${mediaId}`, { method: "DELETE" }),
  batchDeleteMedia: (mediaIds: string[]) =>
    apiFetch<{ deleted_count: number }>("/api/media/batch-delete", {
      method: "POST",
      body: JSON.stringify({ media_ids: mediaIds }),
    }),
  clearAllMedia: () =>
    apiFetch<{ deleted_count: number }>("/api/media/clear-all", { method: "POST" }),
  pruneMissingMedia: () =>
    apiFetch<{ deleted_count: number; pruned_ids: string[] }>("/api/media/prune-missing", {
      method: "POST",
    }),
  deleteEvent: (eventId: string) =>
    apiFetch<{ deleted: boolean; event_id: string }>(`/api/events/${eventId}`, { method: "DELETE" }),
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
  screenFrame: (mediaId: string, t: number, policyId = "default") =>
    apiFetch<{
      timestamp_s: number;
      actual_pts_s: number;
      flagged: boolean;
      visual_ops: EditManifest["visual_ops"];
      skip_frame: boolean;
      cached: boolean;
      latency_ms: number;
      scope_note: string;
    }>(
      `/api/media/${mediaId}/screen-frame?t=${encodeURIComponent(t.toFixed(3))}&policy_id=${encodeURIComponent(policyId)}`,
      { method: "POST" },
    ),
  screenFirstFrame: (mediaId: string, policyId = "default") =>
    apiFetch<{
      flagged: boolean;
      visual_ops: EditManifest["visual_ops"];
      skip_first_frame: boolean;
      latency_ms: number;
    }>(`/api/media/${mediaId}/screen-first-frame?policy_id=${encodeURIComponent(policyId)}`, {
      method: "POST",
    }),
  startLookahead: (
    mediaId: string,
    payload: {
      position_s: number;
      window_s?: number;
      continue_background?: boolean;
      sample_fps?: number;
      wait_first_chunk?: boolean;
    },
  ) =>
    apiFetch<{
      scheduled: boolean;
      already_covered?: boolean;
      in_progress?: boolean;
      job_id?: string;
      safe_to_play: boolean;
      position_s: number;
      coverage: CoverageReport;
    }>(`/api/media/${mediaId}/lookahead`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getLookaheadStatus: (mediaId: string, t: number, bufferS = 4.0) =>
    apiFetch<{
      media_id: string;
      position_s: number;
      safe_to_play: boolean;
      lookahead_running: boolean;
      job: JobStatus | null;
      last_error: string | null;
      coverage: CoverageReport;
    }>(`/api/media/${mediaId}/lookahead-status?t=${encodeURIComponent(t.toFixed(3))}&buffer_s=${bufferS}`),
  cancelLookahead: (mediaId: string) =>
    apiFetch<{ cancelled: boolean; media_id: string }>(`/api/media/${mediaId}/lookahead/cancel`, {
      method: "POST",
    }),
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
      use_cache?: boolean;
      job_id?: string;
    },
  ) =>
    apiFetch<{
      job_id: string;
      cache_status?: string;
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
  createPolicy: (name: string, cloneFromId = "default") =>
    apiFetch<PolicyRecord>("/api/policies", {
      method: "POST",
      body: JSON.stringify({ name, clone_from_id: cloneFromId }),
    }),
  renamePolicy: (policyId: string, name: string) =>
    apiFetch<PolicyRecord>(`/api/policies/${policyId}`, {
      method: "PATCH",
      body: JSON.stringify({ name }),
    }),
  duplicatePolicy: (policyId: string, name?: string) =>
    apiFetch<PolicyRecord>(`/api/policies/${policyId}/duplicate`, {
      method: "POST",
      body: JSON.stringify({ name: name ?? "" }),
    }),
  deletePolicy: (policyId: string) =>
    apiFetch<{ deleted: boolean; policy_id: string }>(`/api/policies/${policyId}`, {
      method: "DELETE",
    }),
  resetPolicy: (policyId: string) =>
    apiFetch<PolicyRecord>(`/api/policies/${policyId}/reset`, {
      method: "POST",
    }),
  savePolicy: (
    policyId: string,
    name: string,
    rules: Record<string, PolicyRule>,
    conservativeSceneProtection?: boolean,
  ) =>
    apiFetch<PolicyRecord>(`/api/policies/${policyId}`, {
      method: "PUT",
      body: JSON.stringify({
        name,
        rules,
        ...(conservativeSceneProtection !== undefined
          ? { conservative_scene_protection: conservativeSceneProtection }
          : {}),
      }),
    }),
  getManifest: (mediaId: string, policyId = "default") =>
    apiFetch<EditManifest>(`/api/media/${mediaId}/manifest?policy_id=${encodeURIComponent(policyId)}`),
  getWaveform: (mediaId: string, bins = 180) =>
    apiFetch<{ has_audio: boolean; peaks: number[] }>(`/api/media/${mediaId}/waveform?bins=${bins}`),
  getSubtitles: (mediaId: string, policyId = "default") =>
    apiFetch<{
      has_subtitles: boolean;
      cues: Array<{ start_s: number; end_s: number; text: string; redacted: boolean }>;
    }>(`/api/media/${mediaId}/subtitles?policy_id=${encodeURIComponent(policyId)}`),
  exportMedia: (mediaId: string, policyId = "default", jobId?: string) =>
    apiFetch<ExportResult>(`/api/media/${mediaId}/export`, {
      method: "POST",
      body: JSON.stringify({ policy_id: policyId, job_id: jobId }),
    }),
  filteredStatus: (mediaId: string, policyId = "default") =>
    apiFetch<{ ready: boolean; manifest_hash: string; size_bytes: number; unanalyzed_count: number }>(
      `/api/media/${mediaId}/filtered-status?policy_id=${encodeURIComponent(policyId)}`,
    ),
  prepareFiltered: (mediaId: string, policyId = "default", jobId?: string) => {
    const params = new URLSearchParams({ policy_id: policyId });
    if (jobId) params.set("job_id", jobId);
    return apiFetch<{ ready: boolean; cached: boolean; manifest_hash: string; render_time_s: number }>(
      `/api/media/${mediaId}/prepare-filtered?${params.toString()}`,
      { method: "POST" },
    );
  },
  filteredStreamUrl: (mediaId: string, policyId = "default", manifestHash = "") =>
    apiUrl(
      `/api/media/${mediaId}/filtered-stream?policy_id=${encodeURIComponent(policyId)}&v=${encodeURIComponent(manifestHash)}`,
    ),
  previewUrl: (mediaId: string, timestampS: number, safe: boolean, eventId?: string) => {
    const params = new URLSearchParams({
      t: timestampS.toFixed(3),
      safe: safe ? "true" : "false",
    });
    if (eventId) params.set("event_id", eventId);
    return apiUrl(`/api/media/${mediaId}/preview?${params.toString()}`);
  },
  streamUrl: (mediaId: string, startS = 0, audioStream = 0) => {
    const params = new URLSearchParams();
    if (startS > 0.05) params.set("start", startS.toFixed(3));
    if (audioStream > 0) params.set("audio_stream", String(audioStream));
    const q = params.toString();
    return apiUrl(q ? `/api/media/${mediaId}/stream?${q}` : `/api/media/${mediaId}/stream`);
  },
};
