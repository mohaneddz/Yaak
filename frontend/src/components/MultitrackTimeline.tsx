import React, { useMemo, useState } from "react";
import { EyeOff, Film, Layers, MessageSquare, Sparkles } from "lucide-react";
import type { CoverageReport, EditManifest, EventRecord } from "../types";
import { formatShortTime, humanCategory } from "../utils/format";

interface MultitrackTimelineProps {
  durationS: number;
  currentTimeS: number;
  hasAudio: boolean;
  waveformPeaks: number[];
  events: EventRecord[];
  sceneBoundaries: number[];
  manifest: EditManifest | null;
  coverage: CoverageReport | null;
  selectedEventId: string | null;
  busy: boolean;
  onSeek: (t: number) => void;
  onSelectEvent: (ev: EventRecord) => void;
  onAnalyze: () => void;
}

export const MultitrackTimeline: React.FC<MultitrackTimelineProps> = ({
  durationS,
  currentTimeS,
  hasAudio,
  waveformPeaks,
  events,
  sceneBoundaries,
  manifest,
  coverage,
  selectedEventId,
  busy,
  onSeek,
  onSelectEvent,
  onAnalyze,
}) => {
  const safeDur = Math.max(0.1, durationS);
  const [zoom, setZoom] = useState<1 | 2 | 4>(1);
  const [eventFilter, setEventFilter] = useState<"all" | "review">("all");

  const toReviewEvents = useMemo(
    () => events.filter((e) => e.review_status === "pending"),
    [events],
  );

  const filteredEvents = useMemo(
    () => (eventFilter === "review" ? toReviewEvents : events),
    [events, toReviewEvents, eventFilter],
  );

  const visualEvents = useMemo(
    () => filteredEvents.filter((e) => e.category !== "profanity"),
    [filteredEvents],
  );
  const dialogueEvents = useMemo(
    () => filteredEvents.filter((e) => e.category === "profanity"),
    [filteredEvents],
  );

  // Only genuine scene cuts or skip intervals — never a fake full-length placeholder bar
  const skipIntervals = manifest?.skip_intervals ?? [];
  const realSceneCuts = useMemo(
    () => sceneBoundaries.filter((b) => b > 0.1 && b < safeDur - 0.1),
    [sceneBoundaries, safeDur],
  );
  const showSceneTrack = skipIntervals.length > 0 || realSceneCuts.length > 0;
  const showDialogueTrack = hasAudio || dialogueEvents.length > 0;

  const ticks = useMemo(() => {
    const count = 6;
    return Array.from({ length: count + 1 }, (_, i) => (safeDur * i) / count);
  }, [safeDur]);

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

  return (
    <div className="timeline-dock">
      <div className="timeline-toolbar">
        <div className="row" style={{ gap: 14 }}>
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

          <span className="status-dot-label" title={coverageTooltip}>
            <span className={coverage?.fully_analyzed ? "dot-sage" : "dot-amber"} />
            {conciseCoverage}
          </span>

          {toReviewEvents.length > 0 && (
            <button
              className="btn-ghost"
              style={{
                padding: "3px 8px",
                fontSize: 11.5,
                color: "#e5af68",
                border: "1px solid var(--amber-border)",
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

          <div className="segmented" role="group" aria-label="Timeline zoom">
            {([1, 2, 4] as const).map((z) => (
              <button key={z} className={zoom === z ? "active" : ""} onClick={() => setZoom(z)}>
                {z}×
              </button>
            ))}
          </div>
        </div>
      </div>

      <div style={{ overflowX: zoom > 1 ? "auto" : "hidden" }}>
        <div className="multitrack-grid" style={{ minWidth: zoom > 1 ? `${zoom * 100}%` : undefined }}>
          {/* Ruler row */}
          <div className="ruler-corner" />
          <div className="ruler-bar" onClick={handleTrackSeek} title="Click to seek">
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

          {/* Track 1: Visual filter (real visual detections only) */}
          <div className="track-label" title="Detected visual intervals (nudity, kissing, intimacy, swimwear)">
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
                title={`${humanCategory(ev.category)} • ${formatShortTime(ev.start_s)}–${formatShortTime(ev.end_s)} (${Math.round(ev.confidence * 100)}%) • ${ev.review_status}`}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectEvent(ev);
                }}
              />
            ))}
            <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
          </div>

          {/* Track 2: Audio & Dialogue (real FFmpeg audio waveform + real profanity intervals) */}
          {showDialogueTrack && (
            <>
              <div className="track-label" title="Real audio waveform and detected profanity intervals">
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
                    title={`Profanity • ${formatShortTime(ev.start_s)}–${formatShortTime(ev.end_s)} • ${ev.review_status}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectEvent(ev);
                    }}
                  />
                ))}
                <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
              </div>
            </>
          )}

          {/* Track 3: Skips / Scene cuts (only shown when real skips or scene cuts exist) */}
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

          {/* Track 4: Coverage (clearly separates scanned vs unscanned intervals) */}
          <div className="track-label" title="Scanned vs unscanned intervals">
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
                  width: `${((iv.end_s - iv.start_s) / safeDur) * 100}%`,
                }}
                title={`Scanned: ${formatShortTime(iv.start_s)}–${formatShortTime(iv.end_s)}`}
              />
            ))}
            {coverage?.unanalyzed_intervals.map((iv, idx) => (
              <div
                key={`un-${idx}`}
                className="track-clip unanalyzed"
                style={{
                  left: `${(iv.start_s / safeDur) * 100}%`,
                  width: `${((iv.end_s - iv.start_s) / safeDur) * 100}%`,
                }}
                title={`Unscanned: ${formatShortTime(iv.start_s)}–${formatShortTime(iv.end_s)}`}
              />
            ))}
            {!coverage && (
              <div
                className="track-clip unanalyzed"
                style={{ left: "0%", width: "100%" }}
                title="Unscanned clip"
              />
            )}
            <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
          </div>
        </div>
      </div>
    </div>
  );
};
