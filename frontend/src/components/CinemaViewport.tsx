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

interface CinemaViewportProps {
  media: MediaItem;
  currentTimeS: number;
  events: EventRecord[];
  manifest: EditManifest | null;
  coverage: CoverageReport | null;
  safePreview: boolean;
  /** When true (Watch mode), unanalyzed intervals are strictly concealed so unverified frames never show. */
  enforceSafeUnanalyzed?: boolean;
  /** When provided, plays a pre-rendered, cached filtered MP4 (Strict Viewing Mode) where leaks are impossible. */
  strictStreamUrl?: string | null;
  onToggleSafePreview: (next: boolean) => void;
  onTimeUpdate: (t: number) => void;
  onJumpPrevEvent: () => void;
  onJumpNextEvent: () => void;
}

export const CinemaViewport: React.FC<CinemaViewportProps> = ({
  media,
  currentTimeS,
  events,
  manifest,
  coverage,
  safePreview,
  enforceSafeUnanalyzed = false,
  strictStreamUrl = null,
  onToggleSafePreview,
  onTimeUpdate,
  onJumpPrevEvent,
  onJumpNextEvent,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const frameRef = useRef<HTMLDivElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [volume, setVolume] = useState(0.8);
  const [muted, setMuted] = useState(false);
  const [streamOffsetS, setStreamOffsetS] = useState(0);
  const [audioStream, setAudioStream] = useState(0);
  // Zero-leak curtain during seek, load, or MKV transcode buffer transitions
  const [isTransitioning, setIsTransitioning] = useState(false);

  const isStrictMode = Boolean(strictStreamUrl);

  // Reset stream offset & track when active media changes
  useEffect(() => {
    setStreamOffsetS(0);
    setAudioStream(0);
    setPlaying(false);
    setIsTransitioning(false);
  }, [media.id]);

  // Brief zero-leak guard whenever the active policy/manifest changes in live overlay mode
  const manifestSig = manifest
    ? `${manifest.policy_id}:${manifest.visual_ops.length}:${manifest.audio_ops.length}:${manifest.skip_intervals.length}`
    : "";
  useEffect(() => {
    if (isStrictMode || !manifestSig) return;
    setIsTransitioning(true);
    const id = window.setTimeout(() => setIsTransitioning(false), 60);
    return () => window.clearTimeout(id);
  }, [manifestSig, isStrictMode]);

  // Guard fullscreen transitions so browser repaint never flashes an unmasked frame
  useEffect(() => {
    if (isStrictMode) return;
    const onFsChange = () => {
      setIsTransitioning(true);
      window.setTimeout(() => setIsTransitioning(false), 80);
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

  // Apply live audio muting during audio_ops, skip intervals, transitions, or concealed unanalyzed intervals
  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    if (isStrictMode) {
      el.volume = volume;
      el.muted = muted;
      return;
    }
    const inAudioOp =
      manifest?.audio_ops.some((op) => currentTimeS >= op.start_s && currentTimeS <= op.end_s) ??
      false;
    const muteForSafety = isTransitioning || activeSkip !== null || (enforceSafeUnanalyzed && inUnanalyzed);
    el.volume = volume;
    el.muted = muted || inAudioOp || muteForSafety;
  }, [volume, muted, currentTimeS, manifest, isTransitioning, activeSkip, enforceSafeUnanalyzed, inUnanalyzed, isStrictMode]);

  // High-frequency (~60 Hz) rAF sync while playing so visual masks, audio mutes, and skips
  // engage within 1 frame (~16 ms) rather than waiting on HTML5's ~250 ms onTimeUpdate tick.
  useEffect(() => {
    if (!playing || isStrictMode) return;
    let rafId = 0;
    const tick = () => {
      const el = videoRef.current;
      if (el && !el.paused) {
        const t = media.browser_compatible ? el.currentTime : streamOffsetS + el.currentTime;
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
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [playing, media.browser_compatible, media.duration_s, streamOffsetS, manifest, onTimeUpdate]);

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
  const concealUnanalyzedNow = !isStrictMode && enforceSafeUnanalyzed && inUnanalyzed;
  const opaqueCurtainActive =
    !isStrictMode && (isTransitioning || fullFrameBlackout || activeSkip !== null || concealUnanalyzedNow);

  const activeOverlayBoxes = activeVisualOps
    .filter((op) => op.action === "blur_region" || op.action === "cover_region")
    .map((op) => {
      const ev = events.find((e) => e.id === op.event_id);
      if (!ev || ev.tracked_regions.length === 0) {
        return {
          key: op.event_id,
          opaque: op.action === "cover_region",
          left: 0,
          top: 0,
          width: 100,
          height: 100,
        };
      }
      const box = ev.tracked_regions.reduce((best, cur) =>
        Math.abs(cur.timestamp_s - currentTimeS) < Math.abs(best.timestamp_s - currentTimeS)
          ? cur
          : best,
      );
      return {
        key: op.event_id,
        opaque: op.action === "cover_region",
        left: (box.x / Math.max(1, media.width)) * 100,
        top: (box.y / Math.max(1, media.height)) * 100,
        width: (box.w / Math.max(1, media.width)) * 100,
        height: (box.h / Math.max(1, media.height)) * 100,
      };
    });

  return (
    <div className="viewport-stage">
      <div
        ref={frameRef}
        className={`cinema-frame ${safePreview || fullFrameBlur ? "safe-blurred" : ""}`}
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
          onCanPlay={() => setIsTransitioning(false)}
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
              {concealUnanalyzedNow
                ? "Unscanned interval concealed — run analysis in Studio first"
                : activeSkip
                  ? "Skipping filtered interval…"
                  : isTransitioning
                    ? "Seeking filtered stream…"
                    : "Filtered frame concealed"}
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

        <div style={{ position: "absolute", top: 12, left: 12, display: "flex", gap: 8 }}>
          {isStrictMode && (
            <div className="viewport-pill" style={{ borderColor: "rgba(111, 190, 145, 0.45)", color: "var(--sage)" }}>
              <Shield size={12} />
              <span>Strict pre-rendered stream</span>
            </div>
          )}
          {safePreview && (
            <div className="viewport-pill">
              <Shield size={12} color="#b99ee2" />
              <span>Safe preview</span>
            </div>
          )}
          {inUnanalyzed && (
            <div className="viewport-pill amber">
              <AlertTriangle size={12} />
              <span>Unscanned — not verified</span>
            </div>
          )}
        </div>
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

          {!media.browser_compatible && media.audio_stream_count > 1 && (
            <select
              value={audioStream}
              onChange={(e) => {
                setIsTransitioning(true);
                setStreamOffsetS(currentTimeS);
                setAudioStream(parseInt(e.target.value, 10) || 0);
              }}
              aria-label="Audio track"
              style={{ padding: "2px 6px", fontSize: 11.5, marginLeft: 4 }}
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
          <label className="veil-switch" title="Keep sensitive frames blurred by default (S)">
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
