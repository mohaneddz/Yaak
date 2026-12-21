import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Maximize2,
  Pause,
  Play,
  Shield,
  SkipBack,
  SkipForward,
  Volume2,
  VolumeX,
} from "lucide-react";
import { api } from "../api";
import type { CoverageReport, EditManifest, EventRecord, MediaItem } from "../types";
import { formatTimecode } from "../utils/format";

export type UnscannedBehavior = "show" | "blur" | "cover";

export interface SubtitleCue {
  start_s: number;
  end_s: number;
  text: string;
  redacted: boolean;
}

interface CinemaViewportProps {
  media: MediaItem;
  currentTimeS: number;
  events: EventRecord[];
  manifest: EditManifest | null;
  coverage: CoverageReport | null;
  safePreview: boolean;
  unscannedBehavior?: UnscannedBehavior;
  subtitleCues?: SubtitleCue[];
  /** When provided, plays a pre-rendered, cached filtered MP4 (Strict Viewing Mode) where leaks are impossible. */
  strictStreamUrl?: string | null;
  onToggleSafePreview: (next: boolean) => void;
  onTimeUpdate: (t: number) => void;
  onJumpPrevEvent: () => void;
  onJumpNextEvent: () => void;
}

const PLAYBACK_RATES = [0.5, 0.75, 1, 1.25, 1.5, 2];

export const CinemaViewport: React.FC<CinemaViewportProps> = ({
  media,
  currentTimeS,
  events,
  manifest,
  coverage,
  safePreview,
  unscannedBehavior = "show",
  subtitleCues = [],
  strictStreamUrl = null,
  onToggleSafePreview,
  onTimeUpdate,
  onJumpPrevEvent,
  onJumpNextEvent,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const frameRef = useRef<HTMLDivElement | null>(null);
  const bleepCtxRef = useRef<AudioContext | null>(null);
  const bleepOscRef = useRef<OscillatorNode | null>(null);
  const bleepGainRef = useRef<GainNode | null>(null);

  const [playing, setPlaying] = useState(false);
  const [volume, setVolume] = useState(0.8);
  const [muted, setMuted] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [streamOffsetS, setStreamOffsetS] = useState(0);
  const [audioStream, setAudioStream] = useState(0);
  // Zero-leak curtain during seek, load, or MKV transcode buffer transitions
  const [isTransitioning, setIsTransitioning] = useState(false);

  const isStrictMode = Boolean(strictStreamUrl);

  // Reset stream offset & track when active media changes (never resets safePreview)
  useEffect(() => {
    setStreamOffsetS(0);
    setAudioStream(0);
    setPlaying(false);
    setIsTransitioning(false);
  }, [media.id]);

  // Apply playbackRate without resetting safePreview or seeking
  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate, media.id]);

  // Brief zero-leak guard whenever the active policy/manifest changes in live overlay mode
  const manifestSig = manifest
    ? `${manifest.policy_id}:${manifest.visual_ops.length}:${manifest.audio_ops.length}:${manifest.skip_intervals.length}`
    : "";
  useEffect(() => {
    if (isStrictMode || !manifestSig) return;
    setIsTransitioning(true);
    const id = window.setTimeout(() => setIsTransitioning(false), 50);
    return () => window.clearTimeout(id);
  }, [manifestSig, isStrictMode]);

  // Guard fullscreen transitions so browser repaint never flashes an unmasked frame
  useEffect(() => {
    if (isStrictMode) return;
    const onFsChange = () => {
      setIsTransitioning(true);
      window.setTimeout(() => setIsTransitioning(false), 70);
    };
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, [isStrictMode]);

  // Sync external seeks into video element with zero-leak curtain & pre-seek mute
  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    if (isStrictMode || media.browser_compatible) {
      if (Math.abs(el.currentTime - currentTimeS) > 0.18) {
        if (!isStrictMode) {
          el.muted = true;
          setIsTransitioning(true);
        }
        el.currentTime = Math.max(0, Math.min(media.duration_s, currentTimeS));
      }
    } else {
      const actualT = streamOffsetS + el.currentTime;
      if (Math.abs(actualT - currentTimeS) > 0.75) {
        el.muted = true;
        setIsTransitioning(true);
        setStreamOffsetS(Math.max(0, Math.min(media.duration_s, currentTimeS)));
      }
    }
  }, [currentTimeS, media.duration_s, media.browser_compatible, streamOffsetS, isStrictMode]);

  const inUnanalyzed =
    !coverage ||
    coverage.unanalyzed_intervals.some((iv) => currentTimeS >= iv.start_s && currentTimeS <= iv.end_s);

  const activeSkip =
    manifest?.skip_intervals.find((sk) => currentTimeS >= sk.start_s && currentTimeS < sk.end_s - 0.03) ??
    null;

  const activeAudioOp =
    manifest?.audio_ops.find((op) => currentTimeS >= op.start_s && currentTimeS <= op.end_s) ??
    null;

  const isBleepingNow =
    !isStrictMode && playing && !muted && activeAudioOp?.action === "bleep_audio";

  // Live Web Audio 1 kHz bleep oscillator during bleep_audio intervals
  useEffect(() => {
    if (isBleepingNow) {
      try {
        if (!bleepCtxRef.current) {
          bleepCtxRef.current = new AudioContext();
        }
        const ctx = bleepCtxRef.current;
        if (ctx.state === "suspended") {
          ctx.resume().catch(() => {});
        }
        if (!bleepOscRef.current) {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.type = "sine";
          osc.frequency.value = 1000;
          gain.gain.value = Math.max(0.05, volume * 0.16);
          osc.connect(gain);
          gain.connect(ctx.destination);
          osc.start();
          bleepOscRef.current = osc;
          bleepGainRef.current = gain;
        } else if (bleepGainRef.current) {
          bleepGainRef.current.gain.value = Math.max(0.05, volume * 0.16);
        }
      } catch {
        // ignore autoplay audio restrictions
      }
    } else if (bleepOscRef.current) {
      try {
        bleepOscRef.current.stop();
        bleepOscRef.current.disconnect();
      } catch {
        // ignore
      }
      bleepOscRef.current = null;
      bleepGainRef.current = null;
    }
  }, [isBleepingNow, volume]);

  useEffect(() => {
    return () => {
      if (bleepOscRef.current) {
        try {
          bleepOscRef.current.stop();
        } catch {
          // ignore
        }
      }
      if (bleepCtxRef.current) {
        bleepCtxRef.current.close().catch(() => {});
      }
    };
  }, []);

  // Apply live audio muting during audio_ops, skip intervals, transitions, or covered unscanned intervals
  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    if (isStrictMode) {
      el.volume = volume;
      el.muted = muted;
      return;
    }
    const muteForSafety =
      isTransitioning || activeSkip !== null || (unscannedBehavior === "cover" && inUnanalyzed);
    el.volume = volume;
    el.muted = muted || activeAudioOp !== null || muteForSafety;
  }, [volume, muted, activeAudioOp, isTransitioning, activeSkip, unscannedBehavior, inUnanalyzed, isStrictMode]);

  // Frame-accurate presentation-timestamp sync using requestVideoFrameCallback() when available
  // (eliminates timer drift & overlay lag in WebView2/Chromium), with 60 Hz rAF fallback.
  useEffect(() => {
    if (!playing || isStrictMode) return;
    const el = videoRef.current as (HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    }) | null;
    if (!el) return;

    let cancelled = false;
    let rafId = 0;
    let rvfcId = 0;

    const handleFrameTime = (rawMediaTime: number) => {
      if (cancelled || el.paused) return;
      const t = media.browser_compatible ? rawMediaTime : streamOffsetS + rawMediaTime;
      const hit = manifest?.skip_intervals.find((sk) => t >= sk.start_s && t < sk.end_s - 0.04);
      if (hit) {
        const target = Math.min(media.duration_s, hit.end_s + 0.03);
        setIsTransitioning(true);
        if (media.browser_compatible) {
          el.currentTime = target;
        } else {
          setStreamOffsetS(target);
        }
        onTimeUpdate(Number(target.toFixed(3)));
      } else {
        onTimeUpdate(Number(Math.min(media.duration_s, t).toFixed(3)));
      }
    };

    if (typeof el.requestVideoFrameCallback === "function") {
      const onFrame = (_now: number, meta: { mediaTime: number }) => {
        handleFrameTime(meta.mediaTime);
        if (!cancelled && el.requestVideoFrameCallback) {
          rvfcId = el.requestVideoFrameCallback(onFrame);
        }
      };
      rvfcId = el.requestVideoFrameCallback(onFrame);
      return () => {
        cancelled = true;
        if (el.cancelVideoFrameCallback) el.cancelVideoFrameCallback(rvfcId);
      };
    }

    const tick = () => {
      handleFrameTime(el.currentTime);
      if (!cancelled) rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
    };
  }, [playing, media.browser_compatible, media.duration_s, streamOffsetS, manifest, onTimeUpdate, isStrictMode]);

  const handleVideoTimeUpdate = () => {
    const el = videoRef.current;
    if (!el) return;
    const t = media.browser_compatible ? el.currentTime : streamOffsetS + el.currentTime;

    if (manifest?.skip_intervals.length) {
      const hit = manifest.skip_intervals.find((sk) => t >= sk.start_s && t < sk.end_s - 0.04);
      if (hit && playing) {
        const target = Math.min(media.duration_s, hit.end_s + 0.03);
        setIsTransitioning(true);
        if (media.browser_compatible) {
          el.currentTime = target;
        } else {
          setStreamOffsetS(target);
        }
        onTimeUpdate(Number(target.toFixed(3)));
        return;
      }
    }
    onTimeUpdate(Number(Math.min(media.duration_s, t).toFixed(3)));
  };

  const togglePlay = () => {
    const el = videoRef.current;
    if (!el) return;
    if (el.paused) {
      el.play().catch(() => {});
      setPlaying(true);
    } else {
      el.pause();
      setPlaying(false);
    }
  };

  const toggleFullscreen = () => {
    if (!frameRef.current) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else {
      frameRef.current.requestFullscreen().catch(() => {});
    }
  };

  const activeVisualOps =
    manifest?.visual_ops.filter((op) => currentTimeS >= op.start_s && currentTimeS <= op.end_s) ??
    [];

  const fullFrameBlackout = !isStrictMode && activeVisualOps.some((op) => op.action === "cover_frame");
  const fullFrameBlur = !isStrictMode && activeVisualOps.some((op) => op.action === "obscure_frame");
  const unscannedBlur = !isStrictMode && inUnanalyzed && unscannedBehavior === "blur";
  const unscannedCover = !isStrictMode && inUnanalyzed && unscannedBehavior === "cover";
  const opaqueCurtainActive =
    !isStrictMode && (isTransitioning || fullFrameBlackout || activeSkip !== null || unscannedCover);

  const activeOverlayBoxes = activeVisualOps
    .filter(
      (op) =>
        op.action === "blur_region" ||
        op.action === "cover_region" ||
        op.action === "blur_person" ||
        op.action === "cover_person",
    )
    .map((op) => {
      // Use canonical manifest.regions (already holds whole-person geometry when blur_person/cover_person)
      const boxes =
        op.regions && op.regions.length > 0
          ? op.regions
          : events.find((e) => e.id === op.event_id)?.tracked_regions ?? [];
      if (boxes.length === 0) {
        return {
          key: op.event_id,
          opaque: op.action === "cover_region" || op.action === "cover_person",
          left: 0,
          top: 0,
          width: 100,
          height: 100,
        };
      }
      // Smooth linear interpolation between adjacent TrackedBoxes (eliminates box jumping/flicker)
      let x = boxes[0].x;
      let y = boxes[0].y;
      let w = boxes[0].w;
      let h = boxes[0].h;
      if (currentTimeS <= boxes[0].timestamp_s) {
        ({ x, y, w, h } = boxes[0]);
      } else if (currentTimeS >= boxes[boxes.length - 1].timestamp_s) {
        ({ x, y, w, h } = boxes[boxes.length - 1]);
      } else {
        for (let i = 0; i < boxes.length - 1; i++) {
          const a = boxes[i];
          const b = boxes[i + 1];
          if (currentTimeS >= a.timestamp_s && currentTimeS <= b.timestamp_s) {
            const dt = b.timestamp_s - a.timestamp_s;
            const alpha = dt > 1e-4 ? (currentTimeS - a.timestamp_s) / dt : 0;
            x = a.x + (b.x - a.x) * alpha;
            y = a.y + (b.y - a.y) * alpha;
            w = a.w + (b.w - a.w) * alpha;
            h = a.h + (b.h - a.h) * alpha;
            break;
          }
        }
      }
      return {
        key: op.event_id,
        opaque: op.action === "cover_region" || op.action === "cover_person",
        left: (x / Math.max(1, media.width)) * 100,
        top: (y / Math.max(1, media.height)) * 100,
        width: (w / Math.max(1, media.width)) * 100,
        height: (h / Math.max(1, media.height)) * 100,
      };
    });

  const activeSubCue = subtitleCues.find(
    (c) => currentTimeS >= c.start_s && currentTimeS <= c.end_s,
  );

  return (
    <div className="viewport-stage">
      <div
        ref={frameRef}
        className={`cinema-frame ${safePreview || fullFrameBlur || unscannedBlur ? "safe-blurred" : ""}`}
      >
        <video
          ref={videoRef}
          src={
            strictStreamUrl ||
            api.streamUrl(
              media.id,
              media.browser_compatible ? 0 : streamOffsetS,
              media.browser_compatible ? 0 : audioStream,
            )
          }
          playsInline
          preload="metadata"
          onLoadStart={() => {
            if (!isStrictMode) setIsTransitioning(true);
          }}
          onSeeking={() => {
            if (!isStrictMode) setIsTransitioning(true);
          }}
          onWaiting={() => {
            if (!isStrictMode) setIsTransitioning(true);
          }}
          onCanPlay={() => {
            setIsTransitioning(false);
            if (videoRef.current) videoRef.current.playbackRate = playbackRate;
          }}
          onSeeked={() => setIsTransitioning(false)}
          onTimeUpdate={handleVideoTimeUpdate}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => setPlaying(false)}
          onClick={togglePlay}
        />

        {/* Live censorship mask & zero-leak safety curtain */}
        <div className="cinema-overlay-layer">
          {opaqueCurtainActive && (
            <div
              style={{
                position: "absolute",
                inset: 0,
                background: "#07050a",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                color: "var(--text-muted)",
                fontSize: 12.5,
              }}
            >
              {unscannedCover
                ? "Unscanned interval covered (change in Settings)"
                : activeSkip
                  ? "Skipping filtered interval…"
                  : isTransitioning
                    ? "Seeking…"
                    : "Filtered frame covered"}
            </div>
          )}
          {!isStrictMode &&
            !opaqueCurtainActive &&
            activeOverlayBoxes.map((b) => (
              <div
                key={b.key}
                className={`region-veil-box ${b.opaque ? "opaque" : ""}`}
                style={{
                  left: `${b.left}%`,
                  top: `${b.top}%`,
                  width: `${b.width}%`,
                  height: `${b.height}%`,
                }}
              />
            ))}
        </div>

        {/* Live Subtitle & Redaction overlay */}
        {activeSubCue && !opaqueCurtainActive && (
          <div className="subtitle-cue-overlay">
            <div className={`subtitle-cue-pill ${activeSubCue.redacted ? "redacted" : ""}`}>
              {activeSubCue.text}
            </div>
          </div>
        )}

        {/* Concise status badges only when relevant (no redundant Safe Preview pill) */}
        {(isStrictMode || inUnanalyzed) && (
          <div style={{ position: "absolute", top: 12, left: 12, display: "flex", gap: 8 }}>
            {isStrictMode && (
              <div
                className="viewport-pill"
                style={{ borderColor: "rgba(111, 190, 145, 0.45)", color: "var(--sage)" }}
                title="Masks, audio edits, and skips are baked into this cached stream"
              >
                <Shield size={12} />
                <span>Strict stream</span>
              </div>
            )}
            {inUnanalyzed && (
              <div
                className="viewport-pill amber"
                title="This interval has not been analyzed yet. Click Analyze Clip to scan."
              >
                <AlertTriangle size={12} />
                <span>Unscanned</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Minimal transport bar */}
      <div className="transport-bar">
        <div className="transport-group">
          <button className="icon-btn" onClick={togglePlay} title="Play / Pause (Space)">
            {playing ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <button className="icon-btn" onClick={onJumpPrevEvent} title="Previous event ([)">
            <SkipBack size={14} />
          </button>
          <button className="icon-btn" onClick={onJumpNextEvent} title="Next event (])">
            <SkipForward size={14} />
          </button>
          <button
            className="icon-btn"
            onClick={() => setMuted((m) => !m)}
            title={muted ? "Unmute" : "Mute"}
          >
            {muted || volume === 0 ? <VolumeX size={14} /> : <Volume2 size={14} />}
          </button>
          <input
            type="range"
            className="volume-slider"
            min={0}
            max={1}
            step={0.05}
            value={muted ? 0 : volume}
            onChange={(e) => {
              setMuted(false);
              setVolume(parseFloat(e.target.value));
            }}
            aria-label="Volume"
          />

          <select
            value={playbackRate}
            onChange={(e) => setPlaybackRate(parseFloat(e.target.value) || 1)}
            aria-label="Playback speed"
            title="Playback speed"
            style={{ padding: "3px 24px 3px 8px", fontSize: 11.5, marginLeft: 4 }}
          >
            {PLAYBACK_RATES.map((r) => (
              <option key={r} value={r}>
                {r}×
              </option>
            ))}
          </select>

          {!media.browser_compatible && media.audio_stream_count > 1 && (
            <select
              value={audioStream}
              onChange={(e) => {
                setIsTransitioning(true);
                setStreamOffsetS(currentTimeS);
                setAudioStream(parseInt(e.target.value, 10) || 0);
              }}
              aria-label="Audio track"
              style={{ padding: "3px 24px 3px 8px", fontSize: 11.5, marginLeft: 4 }}
            >
              {Array.from({ length: media.audio_stream_count }, (_, idx) => (
                <option key={idx} value={idx}>
                  Audio {idx + 1}
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="timecode">
          {formatTimecode(currentTimeS, media.fps)}{" "}
          <span className="dim">/ {formatTimecode(media.duration_s, media.fps)}</span>
        </div>

        <div className="transport-group" style={{ gap: 12 }}>
          <label
            className="veil-switch"
            title="Blur the entire viewport manually while reviewing (S). Retains your choice until toggled."
          >
            <input
              type="checkbox"
              checked={safePreview}
              onChange={(e) => onToggleSafePreview(e.target.checked)}
            />
            <span className="switch-track">
              <span className="switch-thumb" />
            </span>
            <span>Safe preview</span>
          </label>

          <button className="icon-btn" onClick={toggleFullscreen} title="Fullscreen">
            <Maximize2 size={14} />
          </button>
        </div>
      </div>
    </div>
  );
};
