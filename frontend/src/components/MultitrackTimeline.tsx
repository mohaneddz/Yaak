import React, { useEffect, useMemo, useState } from "react";
import {
  Check,
  Eye,
  EyeOff,
  Film,
  Layers,
  MessageSquare,
  SkipForward,
  Sparkles,
  Trash2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api } from "../api";
import { ContextMenu, type ContextMenuItem } from "./ContextMenu";
import type { CoverageReport, EditManifest, EventRecord, ReviewStatus, ViewingProtectionMode } from "../types";
import { formatShortTime, humanCategory } from "../utils/format";

const ZOOM_LEVELS = [1, 1.5, 2, 3, 4, 6, 8, 12];

interface MultitrackTimelineProps {
  mediaId: string;
  durationS: number;
  currentTimeS: number;
  hasAudio: boolean;
  waveformPeaks: number[];
  events: EventRecord[];
  sceneBoundaries: number[];
  manifest: EditManifest | null;
  coverage: CoverageReport | null;
  selectedEventId: string | null;
  useCachedAnalysis: boolean;
  viewingProtectionMode: ViewingProtectionMode;
  busy: boolean;
  onToggleUseCache: (next: boolean) => void;
  onSeek: (t: number) => void;
  onSelectEvent: (ev: EventRecord) => void;
  onReviewEvent: (ev: EventRecord, status: ReviewStatus) => void;
  onDeleteEvent: (ev: EventRecord) => void;
  onAnalyze: () => void;
}

export const MultitrackTimeline: React.FC<MultitrackTimelineProps> = ({
  mediaId,
  durationS,
  currentTimeS,
  hasAudio,
  waveformPeaks,
  events,
  sceneBoundaries,
  manifest,
  coverage,
  selectedEventId,
  useCachedAnalysis,
  viewingProtectionMode,
  busy,
  onToggleUseCache,
  onSeek,
  onSelectEvent,
  onReviewEvent,
  onDeleteEvent,
  onAnalyze,
}) => {
  const safeDur = Math.max(0.1, durationS);
  const [zoomIdx, setZoomIdx] = useState(0);
  const [eventFilter, setEventFilter] = useState<"all" | "review">("all");
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number; ev: EventRecord } | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{ pct: number; t: number } | null>(null);

  const zoom = ZOOM_LEVELS[zoomIdx] ?? 1;

  // Numpad + / - / 0 zoom shortcuts for timeline (Shift+Numpad reserved for playback speed)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.shiftKey) return;
      if (e.code === "NumpadAdd" || (e.ctrlKey && e.key === "=")) {
        e.preventDefault();
        setZoomIdx((i) => Math.min(ZOOM_LEVELS.length - 1, i + 1));
      } else if (e.code === "NumpadSubtract" || (e.ctrlKey && e.key === "-")) {
        e.preventDefault();
        setZoomIdx((i) => Math.max(0, i - 1));
      } else if (e.code === "Numpad0") {
        e.preventDefault();
        setZoomIdx(0);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const toReviewEvents = useMemo(
    () => events.filter((e) => e.review_status === "pending"),
    [events],
  );

  const filteredEvents = useMemo(
    () => (eventFilter === "review" ? toReviewEvents : events),
    [events, toReviewEvents, eventFilter],
  );

  const visualEvents = useMemo(
    () => filteredEvents.filter((e) => e.category !== "profanity" && e.category !== "inappropriate_audio"),
    [filteredEvents],
  );
  const dialogueEvents = useMemo(
    () => filteredEvents.filter((e) => e.category === "profanity" || e.category === "inappropriate_audio"),
    [filteredEvents],
  );

  const skipIntervals = manifest?.skip_intervals ?? [];
  const realSceneCuts = useMemo(
    () => sceneBoundaries.filter((b) => b > 0.1 && b < safeDur - 0.1),
    [sceneBoundaries, safeDur],
  );
  const showSceneTrack = skipIntervals.length > 0 || realSceneCuts.length > 0;
  const showDialogueTrack = hasAudio || dialogueEvents.length > 0;

  const ticks = useMemo(() => {
    const count = Math.min(24, Math.max(6, Math.round(6 * zoom)));
    return Array.from({ length: count + 1 }, (_, i) => (safeDur * i) / count);
  }, [safeDur, zoom]);

  const handleTrackSeek = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(Number((ratio * safeDur).toFixed(3)));
  };

  const playheadPct = Math.min(100, Math.max(0, (currentTimeS / safeDur) * 100));

  const conciseCoverage = !coverage || coverage.analyzed_ratio <= 0
    ? "Unscanned"
    : coverage.fully_analyzed
      ? "Scanned 100%"
      : `Scanned ${Math.round(coverage.analyzed_ratio * 100)}%`;

  const coverageTooltip =
    coverage?.coverage_summary ??
    "Not yet analyzed. Sampled frame analysis detects configured categories but does not guarantee zero missed events.";

  const buildEventContextItems = (ev: EventRecord): ContextMenuItem[] => [
    {
      id: "inspect",
      label: "Inspect in Event Review",
      icon: <Eye size={13} />,
      onSelect: () => onSelectEvent(ev),
    },
    {
      id: "jump-start",
      label: `Jump to Start (${formatShortTime(ev.start_s)})`,
      icon: <SkipForward size={13} />,
      onSelect: () => onSeek(ev.start_s),
    },
    {
      id: "confirm",
      label: "Confirm Event",
      icon: <Check size={13} />,
      dividerBefore: true,
      disabled: ev.review_status === "confirmed",
      onSelect: () => onReviewEvent(ev, "confirmed"),
    },
    {
      id: "dismiss",
      label: "Dismiss Event",
      icon: <X size={13} />,
      disabled: ev.review_status === "rejected",
      onSelect: () => onReviewEvent(ev, "rejected"),
    },
    {
      id: "delete",
      label: "Delete Event",
      icon: <Trash2 size={13} />,
      danger: true,
      dividerBefore: true,
      onSelect: () => onDeleteEvent(ev),
    },
  ];

  return (
    <div
      className="timeline-dock"
      onWheel={(e) => {
        if (e.ctrlKey) {
          e.preventDefault();
          if (e.deltaY < 0) setZoomIdx((i) => Math.min(ZOOM_LEVELS.length - 1, i + 1));
          else setZoomIdx((i) => Math.max(0, i - 1));
        }
      }}
    >
      <div className="timeline-toolbar">
        <div className="row" style={{ gap: 12 }}>
          <button
            className="btn-lilac"
            onClick={onAnalyze}
            disabled={busy}
            style={{ padding: "5px 11px", fontSize: 12 }}
          >
            <span className="row" style={{ gap: 6 }}>
              <Sparkles size={13} />
              Analyze Clip
            </span>
          </button>

          <label
            className="veil-switch"
            title={
              useCachedAnalysis
                ? "Reuse valid cached analysis when settings and model versions match"
                : "Bypass cache and run fresh detection, scene cuts, and tracking"
            }
            style={{ fontSize: 11.5 }}
          >
            <input
              type="checkbox"
              checked={useCachedAnalysis}
              disabled={busy}
              onChange={(e) => onToggleUseCache(e.target.checked)}
            />
            <span className="switch-track">
              <span className="switch-thumb" />
            </span>
            <span>Use cached</span>
          </label>

          <span className="status-dot-label" title={coverageTooltip}>
            <span className={coverage?.fully_analyzed ? "dot-ready" : "dot-pending"} />
            {conciseCoverage}
          </span>

          {toReviewEvents.length > 0 && (
            <button
              className="btn-ghost"
              style={{
                padding: "3px 8px",
                fontSize: 11.5,
                color: "var(--lilac-bright)",
                border: "1px dashed var(--lilac-border)",
                borderRadius: 999,
              }}
              title="Jump to next event awaiting review"
              onClick={() => {
                setEventFilter("review");
                const next =
                  toReviewEvents.find((e) => e.start_s > currentTimeS + 0.05) ?? toReviewEvents[0];
                if (next) onSelectEvent(next);
              }}
            >
              {toReviewEvents.length} to review
            </button>
          )}
        </div>

        <div className="row" style={{ gap: 10 }}>
          {events.length > 0 && (
            <div className="segmented" role="group" aria-label="Event filter">
              <button
                className={eventFilter === "all" ? "active" : ""}
                onClick={() => setEventFilter("all")}
              >
                All ({events.length})
              </button>
              <button
                className={eventFilter === "review" ? "active" : ""}
                onClick={() => setEventFilter("review")}
              >
                To review ({toReviewEvents.length})
              </button>
            </div>
          )}

          {/* Compact +/- Timeline Zoom Stepper (distinct from Playback Speed; supports Numpad +/-/0) */}
          <div
            className="stepper-pill"
            role="group"
            aria-label="Timeline zoom"
            title="Timeline zoom (Numpad + / −, Numpad 0 to reset, or Ctrl + Scroll)"
          >
            <button
              type="button"
              disabled={zoomIdx <= 0}
              onClick={() => setZoomIdx((i) => Math.max(0, i - 1))}
              aria-label="Zoom out timeline"
            >
              <ZoomOut size={12} />
            </button>
            <button
              type="button"
              className="stepper-value mono"
              onClick={() => setZoomIdx(0)}
              title="Click or press Numpad 0 to reset zoom to 100%"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              disabled={zoomIdx >= ZOOM_LEVELS.length - 1}
              onClick={() => setZoomIdx((i) => Math.min(ZOOM_LEVELS.length - 1, i + 1))}
              aria-label="Zoom in timeline"
            >
              <ZoomIn size={12} />
            </button>
          </div>
        </div>
      </div>

      <div style={{ overflowX: zoom > 1 ? "auto" : "hidden" }}>
        <div className="multitrack-grid" style={{ minWidth: zoom > 1 ? `${zoom * 100}%` : undefined }}>
          {/* Ruler row with safe hover thumbnail preview */}
          <div className="ruler-corner" />
          <div
            className="ruler-bar"
            onClick={handleTrackSeek}
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
              const quantizedT = Math.round(ratio * safeDur * 2) / 2;
              setHoverInfo({ pct: ratio * 100, t: quantizedT });
            }}
            onMouseLeave={() => setHoverInfo(null)}
            title="Click to seek"
          >
            {hoverInfo && (
              <div
                className="timeline-hover-preview"
                style={{ left: `${Math.max(8, Math.min(92, hoverInfo.pct))}%` }}
              >
                <img
                  src={api.previewUrl(
                    mediaId,
                    hoverInfo.t,
                    viewingProtectionMode !== "unfiltered" ||
                      !(coverage?.analyzed_intervals.some(
                        (iv) => hoverInfo.t >= iv.start_s && hoverInfo.t <= iv.end_s,
                      ) ?? false),
                  )}
                  alt=""
                  className={viewingProtectionMode !== "unfiltered" ? "blurred" : ""}
                />
                <div className="timeline-hover-time mono">{formatShortTime(hoverInfo.t)}</div>
              </div>
            )}
            {ticks.map((t, idx) => (
              <span
                key={idx}
                className="ruler-tick"
                style={{
                  left: `${(t / safeDur) * 100}%`,
                  transform:
                    idx === 0
                      ? "translateX(2px)"
                      : idx === ticks.length - 1
                        ? "translateX(-100%)"
                        : "translateX(-50%)",
                }}
              >
                {formatShortTime(t)}
              </span>
            ))}
            <div className="playhead-line" style={{ left: `${playheadPct}%` }}>
              <div className="playhead-cap" />
            </div>
          </div>

          {/* Track 1: Visual filter */}
          <div className="track-label" title="Detected visual intervals (right-click an event for actions)">
            <EyeOff size={13} />
            <span>Visual</span>
          </div>
          <div className="track-lane" onClick={handleTrackSeek}>
            {visualEvents.map((ev) => (
              <div
                key={ev.id}
                className={`track-clip ${
                  ev.review_status === "confirmed"
                    ? "visual"
                    : ev.review_status === "rejected"
                      ? "visual rejected"
                      : "uncertain"
                } ${selectedEventId === ev.id ? "selected" : ""}`}
                style={{
                  left: `${(ev.start_s / safeDur) * 100}%`,
                  width: `${Math.max(0.8, ((ev.end_s - ev.start_s) / safeDur) * 100)}%`,
                }}
                title={`${humanCategory(ev.category)} • ${formatShortTime(ev.start_s)}–${formatShortTime(ev.end_s)} (${Math.round(ev.confidence * 100)}%) • ${ev.review_status} • Right-click for actions`}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectEvent(ev);
                }}
                onContextMenu={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  setCtxMenu({ x: e.clientX, y: e.clientY, ev });
                }}
              />
            ))}
            <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
          </div>

          {/* Track 2: Audio & Dialogue */}
          {showDialogueTrack && (
            <>
              <div className="track-label" title="Real audio waveform and detected profanity / audio events">
                <MessageSquare size={13} />
                <span>Audio</span>
              </div>
              <div className="track-lane" onClick={handleTrackSeek}>
                {hasAudio && waveformPeaks.length > 0 && (
                  <svg
                    viewBox={`0 0 ${waveformPeaks.length} 30`}
                    preserveAspectRatio="none"
                    style={{
                      position: "absolute",
                      inset: 0,
                      width: "100%",
                      height: "100%",
                      pointerEvents: "none",
                    }}
                  >
                    {waveformPeaks.map((amp, i) => {
                      const h = Math.max(0.8, amp * 13);
                      return (
                        <line
                          key={i}
                          x1={i + 0.5}
                          x2={i + 0.5}
                          y1={15 - h}
                          y2={15 + h}
                          stroke="rgba(185, 158, 226, 0.34)"
                          strokeWidth="0.7"
                        />
                      );
                    })}
                  </svg>
                )}
                {dialogueEvents.map((ev) => (
                  <div
                    key={ev.id}
                    className={`track-clip ${
                      ev.review_status === "confirmed"
                        ? "dialogue"
                        : ev.review_status === "rejected"
                          ? "dialogue rejected"
                          : "uncertain"
                    } ${selectedEventId === ev.id ? "selected" : ""}`}
                    style={{
                      left: `${(ev.start_s / safeDur) * 100}%`,
                      width: `${Math.max(0.8, ((ev.end_s - ev.start_s) / safeDur) * 100)}%`,
                    }}
                    title={`${humanCategory(ev.category)} • ${formatShortTime(ev.start_s)}–${formatShortTime(ev.end_s)} • ${ev.review_status} • Right-click for actions`}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectEvent(ev);
                    }}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      setCtxMenu({ x: e.clientX, y: e.clientY, ev });
                    }}
                  />
                ))}
                <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
              </div>
            </>
          )}

          {/* Track 3: Skips / Scene cuts */}
          {showSceneTrack && (
            <>
              <div className="track-label" title="Skipped intervals and detected scene cuts">
                <Film size={13} />
                <span>Skips</span>
              </div>
              <div className="track-lane" onClick={handleTrackSeek}>
                {realSceneCuts.map((cutS, idx) => (
                  <div
                    key={`cut-${idx}`}
                    style={{
                      position: "absolute",
                      top: 3,
                      bottom: 3,
                      left: `${(cutS / safeDur) * 100}%`,
                      width: 1,
                      background: "rgba(255,255,255,0.22)",
                      pointerEvents: "none",
                    }}
                    title={`Scene cut at ${formatShortTime(cutS)}`}
                  />
                ))}
                {skipIntervals.map((sk, idx) => (
                  <div
                    key={`sk-${idx}`}
                    className="track-clip skip"
                    style={{
                      left: `${(sk.start_s / safeDur) * 100}%`,
                      width: `${Math.max(0.8, ((sk.end_s - sk.start_s) / safeDur) * 100)}%`,
                    }}
                    title={`Skipped interval: ${formatShortTime(sk.start_s)}–${formatShortTime(sk.end_s)}`}
                  />
                ))}
                <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
              </div>
            </>
          )}

          {/* Track 4: Coverage */}
          <div className="track-label" title={coverageTooltip}>
            <Layers size={13} />
            <span>Coverage</span>
          </div>
          <div className="track-lane" onClick={handleTrackSeek}>
            {coverage?.analyzed_intervals.map((iv, idx) => (
              <div
                key={`an-${idx}`}
                className="track-clip analyzed"
                style={{
                  left: `${(iv.start_s / safeDur) * 100}%`,
                  width: `${Math.max(0.6, ((iv.end_s - iv.start_s) / safeDur) * 100)}%`,
                }}
                title={`Analyzed: ${formatShortTime(iv.start_s)}–${formatShortTime(iv.end_s)}`}
              />
            ))}
            {coverage?.unanalyzed_intervals.map((iv, idx) => (
              <div
                key={`un-${idx}`}
                className="track-clip unanalyzed"
                style={{
                  left: `${(iv.start_s / safeDur) * 100}%`,
                  width: `${Math.max(0.6, ((iv.end_s - iv.start_s) / safeDur) * 100)}%`,
                }}
                title={`Unanalyzed gap: ${formatShortTime(iv.start_s)}–${formatShortTime(iv.end_s)}`}
              />
            ))}
            <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
          </div>
        </div>
      </div>

      {ctxMenu && (
        <ContextMenu
          x={ctxMenu.x}
          y={ctxMenu.y}
          items={buildEventContextItems(ctxMenu.ev)}
          onClose={() => setCtxMenu(null)}
        />
      )}
    </div>
  );
};
