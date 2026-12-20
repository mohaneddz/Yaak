import React, { useMemo, useState } from "react";
import { EyeOff, Film, Layers, MessageSquare, Sparkles } from "lucide-react";
import type { CoverageReport, EditManifest, EventRecord } from "../types";
import { formatShortTime, humanCategory } from "../utils/format";

interface MultitrackTimelineProps {
  durationS: number;
  currentTimeS: number;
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
  const [eventFilter, setEventFilter] = useState<"all" | "uncertain">("all");

  const filteredEvents = useMemo(
    () => (eventFilter === "uncertain" ? events.filter((e) => e.uncertain) : events),
    [events, eventFilter],
  );

  const visualEvents = useMemo(
    () => filteredEvents.filter((e) => e.category !== "profanity"),
    [filteredEvents],
  );
  const dialogueEvents = useMemo(
    () => filteredEvents.filter((e) => e.category === "profanity"),
    [filteredEvents],
  );

  const sceneSpans = useMemo(() => {
    const cuts = [0, ...sceneBoundaries.filter((b) => b > 0 && b < safeDur), safeDur];
    const spans: Array<{ start_s: number; end_s: number }> = [];
    for (let i = 0; i < cuts.length - 1; i++) {
      spans.push({ start_s: cuts[i], end_s: cuts[i + 1] });
    }
    return spans;
  }, [sceneBoundaries, safeDur]);

  const ticks = useMemo(() => {
    const count = 6;
    return Array.from({ length: count + 1 }, (_, i) => (safeDur * i) / count);
  }, [safeDur]);

  // Decorative deterministic subtle waveform polyline for the Dialogue track
  const waveformPath = useMemo(() => {
    const pts: string[] = [];
    const samples = 140;
    for (let i = 0; i <= samples; i++) {
      const x = (i / samples) * 1000;
      const amp =
        Math.abs(Math.sin(i * 0.43) * Math.cos(i * 0.19)) * 7 +
        Math.abs(Math.sin(i * 1.17)) * 3;
      const y = 15 + (i % 2 === 0 ? -amp : amp);
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    return pts.join(" ");
  }, []);

  const handleTrackSeek = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    onSeek(Number((ratio * safeDur).toFixed(3)));
  };

  const playheadPct = Math.min(100, Math.max(0, (currentTimeS / safeDur) * 100));
  const uncertainCount = events.filter((e) => e.uncertain && e.review_status === "pending").length;

  return (
    <div className="timeline-dock">
      <div className="timeline-toolbar">
        <div className="row" style={{ gap: 14 }}>
          <button className="btn-lilac" onClick={onAnalyze} disabled={busy} style={{ padding: "5px 11px", fontSize: 12 }}>
            <span className="row" style={{ gap: 6 }}>
              <Sparkles size={13} />
              Analyze Clip
            </span>
          </button>

          <span className="status-dot-label" title="Coverage reflects sampled scan progress, not a guarantee of zero missed frames">
            <span className={coverage?.fully_analyzed ? "dot-sage" : "dot-amber"} />
            {coverage?.coverage_summary ?? "Not yet scanned — unverified"}
          </span>

          {uncertainCount > 0 && (
            <span className="status-dot-label" style={{ color: "#e5af68" }}>
              <span className="dot-amber" />
              {uncertainCount} uncertain
            </span>
          )}
        </div>

        <div className="row" style={{ gap: 10 }}>
          <div className="segmented" role="group" aria-label="Event filter">
            <button
              className={eventFilter === "all" ? "active" : ""}
              onClick={() => setEventFilter("all")}
            >
              All ({events.length})
            </button>
            <button
              className={eventFilter === "uncertain" ? "active" : ""}
              onClick={() => setEventFilter("uncertain")}
            >
              Uncertain ({uncertainCount})
            </button>
          </div>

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
                  idx === 0 ? "translateX(2px)" : idx === ticks.length - 1 ? "translateX(-100%)" : "translateX(-50%)",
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
        <div className="track-label">
          <EyeOff size={13} />
          <span>Visual filter</span>
        </div>
        <div className="track-lane" onClick={handleTrackSeek}>
          {visualEvents.map((ev) => (
            <div
              key={ev.id}
              className={`track-clip ${ev.uncertain ? "uncertain" : "visual"} ${
                ev.review_status === "rejected" ? "rejected" : ""
              } ${selectedEventId === ev.id ? "selected" : ""}`}
              style={{
                left: `${(ev.start_s / safeDur) * 100}%`,
                width: `${Math.max(0.8, ((ev.end_s - ev.start_s) / safeDur) * 100)}%`,
              }}
              title={`${humanCategory(ev.category)} • ${formatShortTime(ev.start_s)}–${formatShortTime(ev.end_s)} (${Math.round(ev.confidence * 100)}%)${ev.uncertain ? " [Uncertain]" : ""}`}
              onClick={(e) => {
                e.stopPropagation();
                onSelectEvent(ev);
              }}
            />
          ))}
          <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
        </div>

        {/* Track 2: Dialogue */}
        <div className="track-label">
          <MessageSquare size={13} />
          <span>Dialogue</span>
        </div>
        <div className="track-lane" onClick={handleTrackSeek}>
          <svg
            viewBox="0 0 1000 30"
            preserveAspectRatio="none"
            style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}
          >
            <polyline
              fill="none"
              stroke="rgba(185, 158, 226, 0.25)"
              strokeWidth="1.2"
              points={waveformPath}
            />
          </svg>
          {dialogueEvents.map((ev) => (
            <div
              key={ev.id}
              className={`track-clip ${ev.uncertain ? "uncertain" : "dialogue"} ${
                ev.review_status === "rejected" ? "rejected" : ""
              } ${selectedEventId === ev.id ? "selected" : ""}`}
              style={{
                left: `${(ev.start_s / safeDur) * 100}%`,
                width: `${Math.max(0.8, ((ev.end_s - ev.start_s) / safeDur) * 100)}%`,
              }}
              title={`Dialogue (${humanCategory(ev.category)}) • ${formatShortTime(ev.start_s)}–${formatShortTime(ev.end_s)}`}
              onClick={(e) => {
                e.stopPropagation();
                onSelectEvent(ev);
              }}
            />
          ))}
          <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
        </div>

        {/* Track 3: Scene edits */}
        <div className="track-label">
          <Film size={13} />
          <span>Scene edits</span>
        </div>
        <div className="track-lane" onClick={handleTrackSeek}>
          {sceneSpans.map((sp, idx) => (
            <div
              key={`sc-${idx}`}
              className="track-clip scene-span"
              style={{
                left: `${(sp.start_s / safeDur) * 100}%`,
                width: `calc(${((sp.end_s - sp.start_s) / safeDur) * 100}% - 2px)`,
              }}
              title={`Scene ${idx + 1}: ${formatShortTime(sp.start_s)}–${formatShortTime(sp.end_s)}`}
            />
          ))}
          {manifest?.skip_intervals.map((sk, idx) => (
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

        {/* Track 4: Coverage */}
        <div className="track-label">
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
              title={`Analyzed: ${formatShortTime(iv.start_s)}–${formatShortTime(iv.end_s)}`}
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
              title={`Unanalyzed (not verified safe): ${formatShortTime(iv.start_s)}–${formatShortTime(iv.end_s)}`}
            />
          ))}
          {!coverage && (
            <div
              className="track-clip unanalyzed"
              style={{ left: "0%", width: "100%" }}
              title="Unanalyzed clip (not verified safe)"
            />
          )}
          <div className="playhead-line" style={{ left: `${playheadPct}%` }} />
        </div>
      </div>
      </div>
    </div>
  );
};
