import React, { useEffect, useState } from "react";
import { ShieldCheck } from "lucide-react";
import { api } from "../api";
import { CinemaViewport, type SubtitleCue, type UnscannedBehavior } from "../components/CinemaViewport";
import { EmptyCinemaArt } from "../components/YaakIllustrations";
import type { CoverageReport, EditManifest, EventRecord, MediaItem, PolicyRecord, ViewingProtectionMode } from "../types";

interface WatchViewProps {
  media: MediaItem | null;
  currentTimeS: number;
  events: EventRecord[];
  manifest: EditManifest | null;
  coverage: CoverageReport | null;
  policies: PolicyRecord[];
  activePolicyId: string;
  safePreview: boolean;
  unscannedBehavior: UnscannedBehavior;
  viewingProtectionMode: ViewingProtectionMode;
  screeningFirstFrame?: boolean;
  protectedBuffering?: boolean;
  firstFrameOps?: EditManifest["visual_ops"];
  subtitleCues: SubtitleCue[];
  onSelectPolicy: (policyId: string) => void;
  onToggleSafePreview: (next: boolean) => void;
  onTimeUpdate: (t: number) => void;
  onSeekRequest?: (t: number) => void;
  onJumpPrevEvent: () => void;
  onJumpNextEvent: () => void;
  onOpenMediaModal: () => void;
}

export const WatchView: React.FC<WatchViewProps> = ({
  media,
  currentTimeS,
  events,
  manifest,
  coverage,
  policies,
  activePolicyId,
  safePreview,
  unscannedBehavior,
  viewingProtectionMode,
  screeningFirstFrame = false,
  protectedBuffering = false,
  firstFrameOps = [],
  subtitleCues,
  onSelectPolicy,
  onToggleSafePreview,
  onTimeUpdate,
  onSeekRequest,
  onJumpPrevEvent,
  onJumpNextEvent,
  onOpenMediaModal,
}) => {
  const [strictMode, setStrictMode] = useState(false);
  const [strictReady, setStrictReady] = useState(false);
  const [strictHash, setStrictHash] = useState("");
  const [preparing, setPreparing] = useState(false);
  const [prepError, setPrepError] = useState<string | null>(null);
  const [showTimeline, setShowTimeline] = useState(false);

  const manifestSig = manifest
    ? `${manifest.policy_id}:${manifest.visual_ops.length}:${manifest.audio_ops.length}:${manifest.skip_intervals.length}`
    : "";

  useEffect(() => {
    if (!media) return;
    let cancelled = false;
    api
      .filteredStatus(media.id, activePolicyId)
      .then((res) => {
        if (!cancelled) {
          setStrictReady(res.ready);
          setStrictHash(res.manifest_hash);
        }
      })
      .catch(() => {
        if (!cancelled) setStrictReady(false);
      });
    return () => {
      cancelled = true;
    };
  }, [media, activePolicyId, manifestSig]);

  const handlePrepareStrict = async () => {
    if (!media) return;
    setPreparing(true);
    setPrepError(null);
    try {
      const res = await api.prepareFiltered(media.id, activePolicyId);
      setStrictReady(res.ready);
      setStrictHash(res.manifest_hash);
      setStrictMode(true);
    } catch (err) {
      setPrepError(err instanceof Error ? err.message : "Failed to prepare strict filtered copy");
    } finally {
      setPreparing(false);
    }
  };

  if (!media) {
    return (
      <div className="watch-stage">
        <div className="surface-block" style={{ maxWidth: 460, textAlign: "center", padding: 36 }}>
          <EmptyCinemaArt />
          <h2 className="serif" style={{ fontSize: 24, margin: "0 0 8px" }}>
            Nothing loaded for viewing
          </h2>
          <p className="muted" style={{ margin: "0 0 18px" }}>
            Open a local video or select one from your Library to watch with live or strict
            pre-rendered filtering.
          </p>
          <button className="btn-lilac" onClick={onOpenMediaModal}>
            Open Media…
          </button>
        </div>
      </div>
    );
  }

  const strictStreamUrl =
    strictMode && strictReady
      ? api.filteredStreamUrl(media.id, activePolicyId, strictHash)
      : null;

  return (
    <div className="watch-stage">
      <div className="watch-player-wrap">
        <div className="row" style={{ justifyContent: "space-between", padding: "0 20px" }}>
          <div>
            <div className="serif" style={{ fontSize: 20 }}>
              {media.filename}
            </div>
            <div className="muted" style={{ fontSize: 12 }}>
              {strictStreamUrl
                ? "Strict Viewing Mode — masks, audio edits, and cuts are baked into a cached filtered stream."
                : "Live Overlay Mode — 60 Hz mask/mute sync with seek curtain. Switch to Strict Mode for zero-leak baked playback."}
            </div>
          </div>

          <div className="row" style={{ gap: 10 }}>
            <button
              className={showTimeline ? "btn-lilac" : ""}
              onClick={() => setShowTimeline((v) => !v)}
              style={{ fontSize: 12, padding: "5px 10px" }}
            >
              {showTimeline ? "Hide Events" : `Events (${events.length})`}
            </button>

            <div className="segmented" role="group" aria-label="Playback filtering mode">
              <button
                className={!strictMode ? "active" : ""}
                onClick={() => setStrictMode(false)}
              >
                Live Overlay
              </button>
              <button
                className={strictMode ? "active" : ""}
                onClick={() => {
                  if (strictReady) setStrictMode(true);
                  else handlePrepareStrict();
                }}
                disabled={preparing}
                title="Plays a cached pre-rendered filtered MP4 where transient seek/overlay leaks are impossible"
              >
                <span className="row" style={{ gap: 5 }}>
                  <ShieldCheck size={12} />
                  {preparing ? "Preparing…" : strictReady ? "Strict (Cached)" : "Strict (Render)"}
                </span>
              </button>
            </div>

            <select
              value={activePolicyId}
              onChange={(e) => onSelectPolicy(e.target.value)}
              aria-label="Viewing profile"
            >
              {policies.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        {prepError && (
          <div className="banner-error" style={{ borderRadius: 6, margin: "0 20px" }}>
            <span>{prepError}</span>
          </div>
        )}

        {strictMode && !strictReady ? (
          <div className="cinema-frame" style={{ minHeight: 360, flexDirection: "column", gap: 14 }}>
            <ShieldCheck size={32} color="#b99ee2" />
            <div className="serif" style={{ fontSize: 22 }}>
              Strict Viewing Mode — Fail-Closed Guard
            </div>
            <p className="muted" style={{ maxWidth: 420, textAlign: "center", margin: 0 }}>
              Strict mode never falls back to unfiltered playback. Prepare the cached pre-rendered
              copy for this profile to watch.
            </p>
            <button className="btn-lilac" disabled={preparing} onClick={handlePrepareStrict}>
              {preparing ? "Rendering Strict Copy…" : "Prepare Strict Copy"}
            </button>
          </div>
        ) : (
          <CinemaViewport
            media={media}
            currentTimeS={currentTimeS}
            events={events}
            manifest={manifest}
            coverage={coverage}
            safePreview={safePreview}
            unscannedBehavior={unscannedBehavior}
            viewingProtectionMode={viewingProtectionMode}
            screeningFirstFrame={screeningFirstFrame}
            protectedBuffering={protectedBuffering}
            firstFrameOps={firstFrameOps}
            subtitleCues={subtitleCues}
            strictStreamUrl={strictStreamUrl}
            onToggleSafePreview={onToggleSafePreview}
            onTimeUpdate={onTimeUpdate}
            onSeekRequest={onSeekRequest}
            onJumpPrevEvent={onJumpPrevEvent}
            onJumpNextEvent={onJumpNextEvent}
          />
        )}

        {showTimeline && (
          <div
            className="surface-block"
            style={{ margin: "0 20px", padding: "10px 14px" }}
          >
            <div className="row muted" style={{ justifyContent: "space-between", fontSize: 11.5, marginBottom: 6 }}>
              <span>Filtered Event Timeline ({events.length} events)</span>
              <span>{coverage?.coverage_summary ?? "Unscanned"}</span>
            </div>
            <div
              style={{
                position: "relative",
                height: 18,
                background: "var(--bg-ink)",
                border: "1px solid var(--border-subtle)",
                borderRadius: 6,
                cursor: "pointer",
                overflow: "hidden",
              }}
              onClick={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                onTimeUpdate(Number((ratio * media.duration_s).toFixed(3)));
              }}
            >
              {events.map((ev) => (
                <div
                  key={ev.id}
                  style={{
                    position: "absolute",
                    top: 2,
                    bottom: 2,
                    left: `${(ev.start_s / Math.max(0.1, media.duration_s)) * 100}%`,
                    width: `${Math.max(0.8, ((ev.end_s - ev.start_s) / Math.max(0.1, media.duration_s)) * 100)}%`,
                    background: ev.uncertain ? "var(--state-pending)" : "var(--lilac)",
                    opacity: ev.review_status === "rejected" ? 0.2 : 0.8,
                    borderRadius: 3,
                  }}
                />
              ))}
              <div
                style={{
                  position: "absolute",
                  top: 0,
                  bottom: 0,
                  width: 2,
                  background: "var(--text-ivory)",
                  left: `${Math.min(100, (currentTimeS / Math.max(0.1, media.duration_s)) * 100)}%`,
                }}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
