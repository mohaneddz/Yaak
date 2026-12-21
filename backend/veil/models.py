from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, model_validator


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


class VisualTarget(str, Enum):
    NONE = "none"
    SENSITIVE_REGIONS = "sensitive_regions"
    ENTIRE_BODY = "entire_body"
    ENTIRE_PERSON = "entire_person"
    ENTIRE_FRAME = "entire_frame"


class VisualMethod(str, Enum):
    NONE = "none"
    BLUR = "blur"
    OPAQUE_HIDE = "opaque_hide"
    PIXELATE = "pixelate"
    BLACKOUT = "blackout"
    SKIP_INTERVAL = "skip_interval"


class AudioAction(str, Enum):
    ORIGINAL = "original"
    MUTE = "mute"
    BLEEP = "bleep"


class SubtitleAction(str, Enum):
    ORIGINAL = "original"
    REDACT = "redact"
    REPLACE = "replace"


_LEGACY_TO_DECOUPLED: dict[PolicyAction, tuple[VisualTarget, VisualMethod, AudioAction, SubtitleAction]] = {
    PolicyAction.IGNORE: (VisualTarget.NONE, VisualMethod.NONE, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
    PolicyAction.MANUAL_REVIEW: (VisualTarget.NONE, VisualMethod.NONE, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
    PolicyAction.BLUR_REGION: (VisualTarget.SENSITIVE_REGIONS, VisualMethod.BLUR, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
    PolicyAction.COVER_REGION: (VisualTarget.SENSITIVE_REGIONS, VisualMethod.OPAQUE_HIDE, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
    PolicyAction.BLUR_PERSON: (VisualTarget.ENTIRE_PERSON, VisualMethod.BLUR, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
    PolicyAction.COVER_PERSON: (VisualTarget.ENTIRE_PERSON, VisualMethod.OPAQUE_HIDE, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
    PolicyAction.OBSCURE_FRAME: (VisualTarget.ENTIRE_FRAME, VisualMethod.BLUR, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
    PolicyAction.COVER_FRAME: (VisualTarget.ENTIRE_FRAME, VisualMethod.BLACKOUT, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
    PolicyAction.SKIP_INTERVAL: (VisualTarget.ENTIRE_FRAME, VisualMethod.SKIP_INTERVAL, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
    PolicyAction.MUTE_AUDIO: (VisualTarget.NONE, VisualMethod.NONE, AudioAction.MUTE, SubtitleAction.ORIGINAL),
    PolicyAction.BLEEP_AUDIO: (VisualTarget.NONE, VisualMethod.NONE, AudioAction.BLEEP, SubtitleAction.ORIGINAL),
    PolicyAction.REPLACE_SUBTITLE: (VisualTarget.NONE, VisualMethod.NONE, AudioAction.ORIGINAL, SubtitleAction.REPLACE),
}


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
    use_cache: bool = True
    profanity_terms: list[str] | None = None
    whisper_model_size: str = "base"
    job_id: str | None = None


class PolicyRule(BaseModel):
    category: str
    enabled: bool | None = None
    action: PolicyAction = PolicyAction.MANUAL_REVIEW
    uncertain_action: PolicyAction = PolicyAction.MANUAL_REVIEW
    visual_target: VisualTarget | None = None
    visual_method: VisualMethod | None = None
    audio_action: AudioAction | None = None
    subtitle_action: SubtitleAction | None = None
    min_confidence: float = Field(default=0.4, ge=0.0, le=1.0)
    padding_s: float = Field(default=0.15, ge=0.0, le=5.0)
    region_margin_pct: float = Field(default=0.12, ge=0.0, le=1.0)
    region_margin_px: int = Field(default=8, ge=0, le=200)
    blur_strength: int = Field(default=25, ge=3, le=100)
    cover_color: str = "black"
    bleep_freq_hz: int = Field(default=1000, ge=200, le=4000)
    replacement_text: str = "[REDACTED]"
    include_pending: bool = True

    @model_validator(mode="after")
    def _sync_legacy_and_decoupled(self) -> "PolicyRule":
        decoupled_provided = any(
            v is not None
            for v in (self.visual_target, self.visual_method, self.audio_action, self.subtitle_action)
        )
        if not decoupled_provided:
            vt, vm, aa, sa = _LEGACY_TO_DECOUPLED.get(
                self.action,
                (VisualTarget.NONE, VisualMethod.NONE, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
            )
            self.visual_target = vt
            self.visual_method = vm
            self.audio_action = aa
            self.subtitle_action = sa
            if self.enabled is None:
                self.enabled = self.action != PolicyAction.IGNORE
        else:
            if self.visual_target is None:
                self.visual_target = VisualTarget.NONE
            if self.visual_method is None:
                self.visual_method = VisualMethod.NONE
            if self.audio_action is None:
                self.audio_action = AudioAction.ORIGINAL
            if self.subtitle_action is None:
                self.subtitle_action = SubtitleAction.ORIGINAL
            if self.enabled is None:
                self.enabled = not (
                    self.visual_method == VisualMethod.NONE
                    and self.audio_action == AudioAction.ORIGINAL
                    and self.subtitle_action == SubtitleAction.ORIGINAL
                )
            # Keep legacy `action` synchronized for backwards-compatible clients
            if not self.enabled:
                self.action = PolicyAction.IGNORE
            elif self.visual_method == VisualMethod.SKIP_INTERVAL:
                self.action = PolicyAction.SKIP_INTERVAL
            elif self.visual_target == VisualTarget.ENTIRE_FRAME and self.visual_method != VisualMethod.NONE:
                self.action = (
                    PolicyAction.OBSCURE_FRAME
                    if self.visual_method in (VisualMethod.BLUR, VisualMethod.PIXELATE)
                    else PolicyAction.COVER_FRAME
                )
            elif self.visual_target in (VisualTarget.ENTIRE_PERSON, VisualTarget.ENTIRE_BODY) and self.visual_method != VisualMethod.NONE:
                self.action = (
                    PolicyAction.BLUR_PERSON
                    if self.visual_method in (VisualMethod.BLUR, VisualMethod.PIXELATE)
                    else PolicyAction.COVER_PERSON
                )
            elif self.visual_target == VisualTarget.SENSITIVE_REGIONS and self.visual_method != VisualMethod.NONE:
                self.action = (
                    PolicyAction.BLUR_REGION
                    if self.visual_method in (VisualMethod.BLUR, VisualMethod.PIXELATE)
                    else PolicyAction.COVER_REGION
                )
            elif self.audio_action == AudioAction.BLEEP:
                self.action = PolicyAction.BLEEP_AUDIO
            elif self.audio_action == AudioAction.MUTE:
                self.action = PolicyAction.MUTE_AUDIO
            elif self.subtitle_action != SubtitleAction.ORIGINAL:
                self.action = PolicyAction.REPLACE_SUBTITLE
            elif self.action != PolicyAction.MANUAL_REVIEW:
                self.action = PolicyAction.IGNORE
        return self


class PolicyRecord(BaseModel):
    id: str
    name: str
    rules: dict[str, PolicyRule]
    updated_at: str
    is_builtin: bool = False
    conservative_scene_protection: bool = False


class PolicyUpdateRequest(BaseModel):
    name: str | None = None
    rules: dict[str, PolicyRule]
    conservative_scene_protection: bool | None = None


class VisualOperation(BaseModel):
    event_id: str
    category: str
    action: PolicyAction  # legacy compatibility
    target: VisualTarget | None = None
    method: VisualMethod | None = None
    start_s: float
    end_s: float
    blur_strength: int = 25
    cover_color: str = "black"
    region_margin_pct: float = 0.0
    region_margin_px: int = 0
    regions: list[TrackedBox] = Field(default_factory=list)

    @model_validator(mode="after")
    def _fill_target_method(self) -> "VisualOperation":
        vt, vm, _, _ = _LEGACY_TO_DECOUPLED.get(
            self.action,
            (VisualTarget.SENSITIVE_REGIONS, VisualMethod.BLUR, AudioAction.ORIGINAL, SubtitleAction.ORIGINAL),
        )
        if self.target is None:
            self.target = vt
        if self.method is None:
            self.method = vm
        return self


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
