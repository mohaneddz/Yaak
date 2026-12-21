export type ReviewStatus = "pending" | "confirmed" | "rejected";

export type PolicyAction =
  | "ignore"
  | "blur_region"
  | "cover_region"
  | "blur_person"
  | "cover_person"
  | "obscure_frame"
  | "cover_frame"
  | "mute_audio"
  | "bleep_audio"
  | "replace_subtitle"
  | "skip_interval"
  | "manual_review";

export type VisualTarget =
  | "none"
  | "sensitive_regions"
  | "entire_body"
  | "entire_person"
  | "entire_frame";

export type VisualMethod =
  | "none"
  | "blur"
  | "opaque_hide"
  | "pixelate"
  | "blackout"
  | "skip_interval";

export type AudioAction = "original" | "mute" | "bleep";
export type SubtitleAction = "original" | "redact" | "replace";

export type ViewingProtectionMode = "unfiltered" | "screen_frame" | "protected_playback";

export interface AppSettings {
  use_cached_analysis: boolean;
  viewing_protection_mode: ViewingProtectionMode;
  pending_behavior: "blur" | "cover" | "show";
  low_conf_behavior: "manual_review" | "blur" | "cover" | "ignore";
  error_behavior: "cover" | "blur";
  lookahead_window_s: number;
}

export type CapabilityStatus = "implemented" | "experimental" | "verification" | "planned";

export type AnalysisMode = "fast" | "balanced" | "thorough" | "adaptive" | "high_frequency" | "every_frame" | "custom";

export interface TimeInterval {
  start_s: number;
  end_s: number;
}

export interface TrackedBox {
  timestamp_s: number;
  x: number;
  y: number;
  w: number;
  h: number;
  confidence: number;
  interpolated: boolean;
}

export interface MediaItem {
  id: string;
  file_path: string;
  filename: string;
  fingerprint: string;
  file_size_bytes: number;
  duration_s: number;
  width: number;
  height: number;
  fps: number;
  video_codec: string | null;
  audio_codec: string | null;
  has_audio: boolean;
  audio_stream_count: number;
  audio_sample_rate: number | null;
  audio_channels: number | null;
  browser_compatible: boolean;
  embedded_subtitle_count: number;
  subtitle_path: string | null;
  scene_boundaries: number[];
  created_at: string;
}

export interface EventRecord {
  id: string;
  media_id: string;
  run_id: string;
  category: string;
  raw_label: string;
  start_s: number;
  end_s: number;
  confidence: number;
  source_model: string;
  tracked_regions: TrackedBox[];
  review_status: ReviewStatus;
  uncertain: boolean;
  uncertainty_reason: string | null;
  metadata: Record<string, unknown>;
}

export interface AnalysisRunRecord {
  id: string;
  media_id: string;
  fingerprint: string;
  detector_id: string;
  model_version: string;
  settings_hash: string;
  status: string;
  cached: boolean;
  event_count: number;
  duration_ms: number;
  frame_count: number;
  analyzed_intervals: TimeInterval[];
  created_at: string;
}

export interface CoverageReport {
  media_id: string;
  duration_s: number;
  analyzed_intervals: TimeInterval[];
  unanalyzed_intervals: TimeInterval[];
  uncertain_event_ids: string[];
  analyzed_ratio: number;
  fully_analyzed: boolean;
  detectors_used: string[];
  modes_used: string[];
  max_sample_fps: number | null;
  coverage_summary: string;
}

export interface SystemDiagnostics {
  version: string;
  python_version: string;
  platform: string;
  all_required_ok: boolean;
  checks: Array<{ name: string; ok: boolean; detail: string }>;
  paths: { data_dir: string; filtered_cache_dir: string; export_dir: string };
}

export interface PolicyRule {
  category: string;
  enabled?: boolean;
  action: PolicyAction;
  uncertain_action: PolicyAction;
  visual_target?: VisualTarget;
  visual_method?: VisualMethod;
  audio_action?: AudioAction;
  subtitle_action?: SubtitleAction;
  min_confidence: number;
  padding_s: number;
  region_margin_pct: number;
  region_margin_px: number;
  blur_strength: number;
  cover_color: string;
  bleep_freq_hz: number;
  replacement_text: string;
  include_pending: boolean;
}

export interface PolicyRecord {
  id: string;
  name: string;
  rules: Record<string, PolicyRule>;
  updated_at: string;
  is_builtin?: boolean;
  conservative_scene_protection?: boolean;
}

export interface EditManifest {
  manifest_version: string;
  media_id: string;
  source_path: string;
  source_fingerprint: string;
  source_duration_s: number;
  policy_id: string;
  policy_name: string;
  visual_ops: Array<{
    event_id: string;
    category: string;
    action: PolicyAction;
    target?: VisualTarget;
    method?: VisualMethod;
    start_s: number;
    end_s: number;
    blur_strength?: number;
    cover_color?: string;
    region_margin_pct?: number;
    region_margin_px?: number;
    regions?: TrackedBox[];
  }>;
  audio_ops: Array<{
    event_id: string;
    category: string;
    action: PolicyAction;
    start_s: number;
    end_s: number;
  }>;
  subtitle_ops: Array<{
    event_id: string;
    category: string;
    start_s: number;
    end_s: number;
    matched_text: string | null;
    replacement_text: string;
  }>;
  skip_intervals: TimeInterval[];
  keep_segments: TimeInterval[];
  manual_review_event_ids: string[];
  uncertain_event_ids: string[];
  unanalyzed_intervals: TimeInterval[];
  expected_output_duration_s: number;
}

export interface ExportResult {
  export_id: string;
  media_id: string;
  policy_id: string;
  output_video_path: string;
  output_subtitle_path: string | null;
  manifest_path: string;
  expected_duration_s: number;
  actual_video_duration_s: number;
  actual_audio_duration_s: number | null;
  av_sync_drift_ms: number | null;
  render_time_s: number;
  render_mode: string;
  manifest: EditManifest;
}

export interface DetectorInfo {
  id: string;
  name: string;
  modality: string;
  model_version: string;
  license: string;
  status: CapabilityStatus;
  supported_categories: string[];
  raw_classes: string[];
  providers: string[];
  notes: string;
}

export interface JobStatus {
  job_id: string;
  kind: string;
  status: string;
  stage: string;
  processed_frames: number;
  total_frames_est: number;
  analyzed_duration_s?: number;
  total_duration_s?: number;
  progress_pct: number;
  indeterminate?: boolean;
  realtime_factor?: number | null;
  elapsed_s: number;
  eta_s: number | null;
  cache_status?: "fresh" | "cached" | "partial" | "completed";
  cancelled: boolean;
  detail: string;
}
