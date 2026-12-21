import type { AudioAction, PolicyAction, SubtitleAction, VisualMethod, VisualTarget } from "../types";

export function formatTimecode(seconds: number, fps = 30): string {
  const s = Math.max(0, seconds);
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const secs = Math.floor(s % 60);
  const frames = Math.floor((s - Math.floor(s)) * Math.max(1, Math.round(fps)));
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(hrs)}:${pad(mins)}:${pad(secs)}:${pad(frames)}`;
}

export function formatShortTime(seconds: number): string {
  const s = Math.max(0, seconds);
  const mins = Math.floor(s / 60);
  const secs = Math.floor(s % 60);
  const tenths = Math.floor((s - Math.floor(s)) * 10);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export const CATEGORY_META: Record<
  string,
  { label: string; kind: "visual" | "dialogue"; description: string; experimental?: boolean }
> = {
  nudity_explicit: {
    label: "Nudity",
    kind: "visual",
    description: "Explicit exposed nudity detections (NudeNet 320n).",
  },
  nudity_partial: {
    label: "Partial Nudity",
    kind: "visual",
    description: "Partial / exposed torso detections (NudeNet + OpenCLIP context).",
  },
  kissing: {
    label: "Kissing",
    kind: "visual",
    description: "Romantic kissing scenes (OpenCLIP ViT-B/32 local GPU/CPU).",
  },
  intimacy: {
    label: "Intimacy",
    kind: "visual",
    description: "Non-explicit romantic intimacy & cuddling.",
  },
  sexual_activity: {
    label: "Sexual Activity",
    kind: "visual",
    description: "Continuous explicit or bedroom sexual scenes (shot-aware temporal classifier).",
  },
  suggestive_scene: {
    label: "Suggestive Scenes",
    kind: "visual",
    description: "Sensual or suggestive scenes with temporal hysteresis.",
    experimental: true,
  },
  revealing_clothing: {
    label: "Revealing Clothing",
    kind: "visual",
    description: "Swimwear, lingerie, and revealing outfits.",
    experimental: true,
  },
  profanity: {
    label: "Profanity",
    kind: "dialogue",
    description: "English, French, Arabic & Algerian Darija profanity in speech or subtitles.",
  },
  inappropriate_audio: {
    label: "Non-Verbal Audio",
    kind: "dialogue",
    description: "Inappropriate non-verbal vocalizations (groaning, panting) separated from singing, crying, and sports.",
  },
};

export const VISIBLE_CATEGORIES: string[] = [
  "nudity_explicit",
  "nudity_partial",
  "revealing_clothing",
  "kissing",
  "sexual_activity",
  "suggestive_scene",
  "profanity",
  "inappropriate_audio",
];

export const PLANNED_CATEGORIES: Array<{ id: string; label: string; note: string }> = [];

export const ACTION_LABELS: Record<PolicyAction, string> = {
  ignore: "Allow",
  blur_region: "Blur",
  cover_region: "Cover",
  blur_person: "Blur person",
  cover_person: "Person",
  obscure_frame: "Blur frame",
  cover_frame: "Blackout",
  mute_audio: "Mute",
  bleep_audio: "Bleep",
  replace_subtitle: "Redact subs",
  skip_interval: "Skip",
  manual_review: "Review",
};

export const VISUAL_TARGET_LABELS: Record<VisualTarget, string> = {
  none: "None",
  sensitive_regions: "Sensitive regions",
  entire_body: "Entire body",
  entire_person: "Entire person",
  entire_frame: "Entire frame",
};

export const VISUAL_METHOD_LABELS: Record<VisualMethod, string> = {
  none: "None",
  blur: "Blur",
  opaque_hide: "Opaque hide",
  pixelate: "Pixelate",
  blackout: "Blackout",
  skip_interval: "Skip interval",
};

export const AUDIO_ACTION_LABELS: Record<AudioAction, string> = {
  original: "Original",
  mute: "Mute",
  bleep: "Bleep (1 kHz)",
};

export const SUBTITLE_ACTION_LABELS: Record<SubtitleAction, string> = {
  original: "Original",
  redact: "Redact (███)",
  replace: "Replace text",
};

export function humanCategory(category: string): string {
  return CATEGORY_META[category]?.label ?? category;
}
