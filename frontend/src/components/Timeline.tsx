import React from "react";
import type { CoverageReport, EditManifest, EventRecord } from "../types";

interface TimelineProps {
  durationS: number;
  currentTimeS: number;
  events: EventRecord[];
  sceneBoundaries: number[];
  manifest: EditManifest | null;
  coverage: CoverageReport | null;
  selectedEventId: string | null;
  onSeek: (t: number) => void;
  onSelectEvent: (ev: EventRecord) => void;
}

function categoryColor(category: string): string {
  switch (category) {
    case "nudity_explicit":
      return "#f05d6c";
    case "nudity_partial":
      return "#f59e42";
    case "revealing_clothing":
      return "#e6c74c";
    case "profanity":
      return "#4f8cff";
    case "test_marker":
      return "#d95bff";
    default:
      return "#7d8ba1";
  }
}

export const Timeline: React.FC<TimelineProps> = ({
  durationS,
  currentTimeS,
  events,
  sceneBoundaries,
  manifest,
  coverage,
  selectedEventId,
  onSeek,
  onSelectEvent,
}) => {
  const safeDur = Math.max(0.1, durationS);

  const handleTrackClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(Number((ratio * safeDur).toFixed(3)));
  };

  const uncertainCount = events.filter((e) => e.uncertain && e.review_status === "pending").length;

  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <span className="muted">
          Playhead: <strong className="mono">{currentTimeS.toFixed(2)}s</strong> /{" "}
          <span className="mono">{safeDur.toFixed(2)}s</span>
        </span>
        <div className="row" style={{ gap: 8 }}>
          {coverage ? (
            <span className={`badge ${coverage.fully_analyzed ? "ok" : "warn"}`}>
              {coverage.fully_analyzed
                ? "100% Analyzed"
                : `${Math.round(coverage.analyzed_ratio * 100)}% Analyzed (${coverage.unanalyzed_intervals.length} unanalyzed)`}
            </span>
          ) : (
            <span className="badge warn">Unanalyzed</span>
          )}
          {uncertainCount > 0 && (
            <span className="badge warn">{uncertainCount} Uncertain</span>
          )}
        </div>
      </div>

      <div className="timeline-track" onClick={handleTrackClick} title="Click to scrub timeline">
        {coverage?.unanalyzed_intervals.map((iv, idx) => (
          <div
            key={`un-${idx}`}
            style={{
              position: "absolute",
              left: `${(iv.start_s / safeDur) * 100}%`,
              width: `${((iv.end_s - iv.start_s) / safeDur) * 100}%`,
              bottom: 0,
              height: 5,
              background: "rgba(245, 185, 66, 0.85)",
              pointerEvents: "none",
            }}
            title={`Unanalyzed interval: ${iv.start_s.toFixed(2)}s – ${iv.end_s.toFixed(2)}s (not verified safe)`}
          />
        ))}

        {coverage?.analyzed_intervals.map((iv, idx) => (
          <div
            key={`an-${idx}`}
            style={{
              position: "absolute",
              left: `${(iv.start_s / safeDur) * 100}%`,
              width: `${((iv.end_s - iv.start_s) / safeDur) * 100}%`,
              bottom: 0,
              height: 5,
              background: "rgba(56, 201, 138, 0.75)",
              pointerEvents: "none",
            }}
            title={`Analyzed interval: ${iv.start_s.toFixed(2)}s – ${iv.end_s.toFixed(2)}s`}
          />
        ))}

        {manifest?.skip_intervals.map((sk, idx) => (
          <div
            key={`sk-${idx}`}
            className="timeline-skip"
            style={{
              left: `${(sk.start_s / safeDur) * 100}%`,
              width: `${((sk.end_s - sk.start_s) / safeDur) * 100}%`,
            }}
          />
        ))}

        {sceneBoundaries.map((b, idx) => (
          <div
            key={`sc-${idx}`}
            className="timeline-scene"
            style={{ left: `${(b / safeDur) * 100}%` }}
            title={`Scene cut at ${b.toFixed(2)}s`}
          />
        ))}

        {events.map((ev) => {
          const isAudio = ev.category === "profanity";
          const top = isAudio ? 28 : 5;
          const opacity = ev.review_status === "rejected" ? 0.25 : 0.9;
          return (
            <div
              key={ev.id}
              className={`timeline-event ${selectedEventId === ev.id ? "selected" : ""}`}
              style={{
                left: `${(ev.start_s / safeDur) * 100}%`,
                width: `${Math.max(0.6, ((ev.end_s - ev.start_s) / safeDur) * 100)}%`,
                top,
                background: categoryColor(ev.category),
                opacity,
                borderStyle: ev.uncertain ? "dashed" : "solid",
                borderColor: ev.uncertain ? "#f5b942" : "rgba(255,255,255,0.25)",
              }}
              title={`${ev.category}${ev.uncertain ? " [UNCERTAIN]" : ""} (${ev.start_s.toFixed(2)}s - ${ev.end_s.toFixed(2)}s, ${(ev.confidence * 100).toFixed(0)}%, ${ev.review_status})`}
              onClick={(e) => {
                e.stopPropagation();
                onSelectEvent(ev);
              }}
            />
          );
        })}

        <div
          className="timeline-playhead"
          style={{ left: `${Math.min(100, (currentTimeS / safeDur) * 100)}%` }}
        />
      </div>

      <div className="row muted" style={{ fontSize: 11, gap: 14 }}>
        <span>Bottom bar: Green = Analyzed, Amber = Unanalyzed</span>
        <span>Dashed amber border: Uncertain event</span>
        <span>Hatched red: Skipped</span>
        <span>Ticks: Scene cuts ({sceneBoundaries.length})</span>
      </div>
    </div>
  );
};
