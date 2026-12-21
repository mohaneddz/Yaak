from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class ReviewStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    REJECTED = "rejected"


class PolicyAction(str, Enum):
    IGNORE = "ignore"
    BLUR_REGION = "blur_region"
    COVER_REGION = "cover_region"
    BLUR_PERSON = "blur_person"
    COVER_PERSON = "cover_person"
    OBSCURE_FRAME = "obscure_frame"
    COVER_FRAME = "cover_frame"
    MUTE_AUDIO = "mute_audio"
    BLEEP_AUDIO = "bleep_audio"
    REPLACE_SUBTITLE = "replace_subtitle"
    SKIP_INTERVAL = "skip_interval"
    MANUAL_REVIEW = "manual_review"


class CapabilityStatus(str, Enum):
    IMPLEMENTED = "implemented"
    EXPERIMENTAL = "experimental"
    VERIFICATION = "verification"
    PLANNED = "planned"


class AnalysisMode(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    THOROUGH = "thorough"
    ADAPTIVE = "adaptive"
    HIGH_FREQUENCY = "high_frequency"
    EVERY_FRAME = "every_frame"
    CUSTOM = "custom"


class TimeInterval(BaseModel):
    start_s: float
    end_s: float


class TrackedBox(BaseModel):
    timestamp_s: float
    x: int
    y: int
    w: int
    h: int
    confidence: float = 1.0
    interpolated: bool = False


class MediaItem(BaseModel):
    id: str
    file_path: str
    filename: str
    fingerprint: str
    file_size_bytes: int
    duration_s: float
    width: int
    height: int
    fps: float
    video_codec: str | None = None
    audio_codec: str | None = None
    has_audio: bool = False
    audio_stream_count: int = 0
    audio_sample_rate: int | None = None
    audio_channels: int | None = None
    browser_compatible: bool = True
    embedded_subtitle_count: int = 0
    subtitle_path: str | None = None
    scene_boundaries: list[float] = Field(default_factory=list)
    created_at: str


class MediaIngestRequest(BaseModel):
    file_path: str
    subtitle_path: str | None = None
    detect_scenes: bool = False


class EventRecord(BaseModel):
    id: str
    media_id: str
    run_id: str
    category: str
    raw_label: str
    start_s: float
    end_s: float
    confidence: float
    source_model: str
    tracked_regions: list[TrackedBox] = Field(default_factory=list)
    review_status: ReviewStatus = ReviewStatus.PENDING
    uncertain: bool = False
    uncertainty_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EventUpdateRequest(BaseModel):
    review_status: ReviewStatus | None = None
    start_s: float | None = None
    end_s: float | None = None
    category: str | None = None


class AnalysisRunRecord(BaseModel):
    id: str
    media_id: str
    fingerprint: str
    detector_id: str
    model_version: str
    settings_hash: str
    settings: dict[str, Any]
    status: str  # completed | cancelled | failed
    cached: bool = False
    event_count: int = 0
    duration_ms: float = 0.0
    frame_count: int = 0
    analyzed_intervals: list[TimeInterval] = Field(default_factory=list)
    created_at: str


class CoverageReport(BaseModel):
    media_id: str
    duration_s: float
    analyzed_intervals: list[TimeInterval] = Field(default_factory=list)
    unanalyzed_intervals: list[TimeInterval] = Field(default_factory=list)
    uncertain_event_ids: list[str] = Field(default_factory=list)
    analyzed_ratio: float = 0.0
    fully_analyzed: bool = False
    detectors_used: list[str] = Field(default_factory=list)
    modes_used: list[str] = Field(default_factory=list)
    max_sample_fps: float | None = None
    coverage_summary: str = "Not yet scanned — unverified"


class AnalysisRequest(BaseModel):
    detector_ids: list[str] = Field(default_factory=lambda: ["nudenet_320n", "subtitle_profanity"])
    analysis_mode: AnalysisMode = AnalysisMode.THOROUGH
    sample_fps: float | None = Field(default=None, gt=0.0, le=30.0)
    skip_frame_noref: bool | None = None
    adaptive_refine: bool | None = None
    refine_fps: float = Field(default=4.0, gt=0.5, le=30.0)
    min_confidence: float = Field(default=0.45, ge=0.05, le=1.0)
    uncertain_min_confidence: float = Field(default=0.35, ge=0.05, le=1.0)
    max_gap_s: float = Field(default=1.0, ge=0.0, le=10.0)
    pad_s: float = Field(default=0.25, ge=0.0, le=5.0)
    region_margin_pct: float = Field(default=0.12, ge=0.0, le=1.0)
    region_margin_px: int = Field(default=8, ge=0, le=200)
    respect_scene_boundaries: bool = True
    force_rerun: bool = False
    profanity_terms: list[str] | None = None
    whisper_model_size: str = "base"
    job_id: str | None = None


class PolicyRule(BaseModel):
    category: str
    action: PolicyAction = PolicyAction.MANUAL_REVIEW
    uncertain_action: PolicyAction = PolicyAction.MANUAL_REVIEW
    min_confidence: float = Field(default=0.4, ge=0.0, le=1.0)
    padding_s: float = Field(default=0.15, ge=0.0, le=5.0)
    region_margin_pct: float = Field(default=0.12, ge=0.0, le=1.0)
    region_margin_px: int = Field(default=8, ge=0, le=200)
    blur_strength: int = Field(default=25, ge=3, le=100)
    cover_color: str = "black"
    bleep_freq_hz: int = Field(default=1000, ge=200, le=4000)
    replacement_text: str = "[REDACTED]"
    include_pending: bool = True


class PolicyRecord(BaseModel):
    id: str
    name: str
    rules: dict[str, PolicyRule]
    updated_at: str


class PolicyUpdateRequest(BaseModel):
    name: str | None = None
    rules: dict[str, PolicyRule]


class VisualOperation(BaseModel):
    event_id: str
    category: str
    action: PolicyAction  # blur_region | cover_region | obscure_frame | cover_frame
    start_s: float
    end_s: float
    blur_strength: int = 25
    cover_color: str = "black"
    region_margin_pct: float = 0.0
    region_margin_px: int = 0
    regions: list[TrackedBox] = Field(default_factory=list)


class AudioOperation(BaseModel):
    event_id: str
    category: str
    action: PolicyAction  # mute_audio | bleep_audio
    start_s: float
    end_s: float
    bleep_freq_hz: int = 1000


class SubtitleOperation(BaseModel):
    event_id: str
    category: str
    start_s: float
    end_s: float
    matched_text: str | None = None
    replacement_text: str = "[REDACTED]"


class EditManifest(BaseModel):
    manifest_version: str = "1.1"
    media_id: str
    source_path: str
    source_fingerprint: str
    source_duration_s: float
    policy_id: str
    policy_name: str
    visual_ops: list[VisualOperation] = Field(default_factory=list)
    audio_ops: list[AudioOperation] = Field(default_factory=list)
    subtitle_ops: list[SubtitleOperation] = Field(default_factory=list)
    skip_intervals: list[TimeInterval] = Field(default_factory=list)
    keep_segments: list[TimeInterval] = Field(default_factory=list)
    manual_review_event_ids: list[str] = Field(default_factory=list)
    uncertain_event_ids: list[str] = Field(default_factory=list)
    unanalyzed_intervals: list[TimeInterval] = Field(default_factory=list)
    expected_output_duration_s: float


class ExportRequest(BaseModel):
    policy_id: str = "default"
    output_filename: str | None = None
    burn_subtitles: bool = False
    prefer_nvenc: bool = False
    job_id: str | None = None


class ExportResult(BaseModel):
    export_id: str
    media_id: str
    policy_id: str
    output_video_path: str
    output_subtitle_path: str | None = None
    manifest_path: str
    expected_duration_s: float
    actual_video_duration_s: float
    actual_audio_duration_s: float | None = None
    av_sync_drift_ms: float | None = None
    render_time_s: float
    render_mode: str = "ffmpeg_filtergraph"
    manifest: EditManifest


class DetectorInfo(BaseModel):
    id: str
    name: str
    modality: str  # visual | subtitle | audio
    model_version: str
    license: str
    status: CapabilityStatus
    supported_categories: list[str]
    raw_classes: list[str] = Field(default_factory=list)
    providers: list[str] = Field(default_factory=list)
    notes: str = ""
