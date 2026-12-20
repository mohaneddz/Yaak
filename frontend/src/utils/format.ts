import type { PolicyAction } from "../types";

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
    description: "Non-explicit romantic intimacy & cuddling (OpenCLIP ViT-B/32).",
  },
  revealing_clothing: {
    label: "Revealing Clothing",
    kind: "visual",
    description: "Swimwear, lingerie, and revealing outfits (NudeNet + OpenCLIP).",
    experimental: true,
  },
  profanity: {
    label: "Profanity",
    kind: "dialogue",
    description: "English, French & Arabic profanity in subtitles or Faster-Whisper ASR.",
  },
  test_marker: {
    label: "Verification Marker",
    kind: "visual",
    description: "Lawful synthetic magenta marker for pipeline verification.",
  },
};

export const PLANNED_CATEGORIES: Array<{ id: string; label: string; note: string }> = [
  { id: "violence", label: "Violence", note: "Feasibility evaluated; not enabled until dedicated validated detector is reliable" },
];

export const ACTION_LABELS: Record<PolicyAction, string> = {
  ignore: "Allow",
  blur_region: "Blur",
  cover_region: "Cover",
  obscure_frame: "Blur frame",
  cover_frame: "Blackout",
  mute_audio: "Mute",
  bleep_audio: "Bleep",
  replace_subtitle: "Redact subs",
  skip_interval: "Skip",
  manual_review: "Review",
};

export function humanCategory(category: string): string {
  return CATEGORY_META[category]?.label ?? category;
}
