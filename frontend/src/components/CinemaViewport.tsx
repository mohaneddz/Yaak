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

  // Reset stream offset when active media changes
  useEffect(() => {
    setStreamOffsetS(0);
    setPlaying(false);
  }, [media.id]);

  // Sync external seeks into video element (native seek for MP4, restart stream offset for MKV/HEVC)
  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    if (media.browser_compatible) {
      if (Math.abs(el.currentTime - currentTimeS) > 0.2) {
        el.currentTime = Math.max(0, Math.min(media.duration_s, currentTimeS));
      }
    } else {
      const actualT = streamOffsetS + el.currentTime;
      if (Math.abs(actualT - currentTimeS) > 0.75) {
        setStreamOffsetS(Math.max(0, Math.min(media.duration_s, currentTimeS)));
      }
    }
  }, [currentTimeS, media.duration_s, media.browser_compatible, streamOffsetS]);

  // Apply live audio muting during manifest audio_ops & volume control
  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    const inAudioOp =
      manifest?.audio_ops.some((op) => currentTimeS >= op.start_s && currentTimeS <= op.end_s) ??
      false;
    el.volume = volume;
    el.muted = muted || inAudioOp;
  }, [volume, muted, currentTimeS, manifest]);

  const handleVideoTimeUpdate = () => {
    const el = videoRef.current;
    if (!el) return;
    const t = media.browser_compatible ? el.currentTime : streamOffsetS + el.currentTime;

    // Auto-skip past manifest skip_intervals during playback
    if (playing && manifest?.skip_intervals.length) {
      const hit = manifest.skip_intervals.find((sk) => t >= sk.start_s && t < sk.end_s - 0.05);
      if (hit) {
        const target = Math.min(media.duration_s, hit.end_s + 0.02);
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

  const inUnanalyzed =
    !coverage ||
    coverage.unanalyzed_intervals.some((iv) => currentTimeS >= iv.start_s && currentTimeS <= iv.end_s);

  const activeVisualOps =
    manifest?.visual_ops.filter((op) => currentTimeS >= op.start_s && currentTimeS <= op.end_s) ??
    [];

  const fullFrameBlackout = activeVisualOps.some((op) => op.action === "cover_frame");
  const fullFrameBlur = activeVisualOps.some((op) => op.action === "obscure_frame");

  // Compute active tracked boxes as percentages of frame dimensions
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
          src={api.streamUrl(media.id, media.browser_compatible ? 0 : streamOffsetS)}
          playsInline
          preload="metadata"
          onTimeUpdate={handleVideoTimeUpdate}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => setPlaying(false)}
          onClick={togglePlay}
        />

        {/* Live censorship mask overlays */}
        <div className="cinema-overlay-layer">
          {fullFrameBlackout && (
            <div style={{ position: "absolute", inset: 0, background: "#07050a" }} />
          )}
          {!fullFrameBlackout &&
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

        {/* Status pills (restrained, never cluttering) */}
        <div style={{ position: "absolute", top: 12, left: 12, display: "flex", gap: 8 }}>
          {safePreview && (
            <div className="viewport-pill">
              <Shield size={12} color="#b99ee2" />
              <span>Safe preview</span>
            </div>
          )}
          {inUnanalyzed && (
            <div className="viewport-pill amber">
              <AlertTriangle size={12} />
              <span>Unanalyzed — not verified safe</span>
            </div>
          )}
        </div>
      </div>

      {/* Minimal transport bar matching mockup */}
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
