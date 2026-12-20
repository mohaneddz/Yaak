import React, { useState } from "react";
import { AlertTriangle, Check, ChevronDown, ChevronRight, X } from "lucide-react";
import type { EventRecord, PolicyAction, PolicyRecord, PolicyRule, ReviewStatus } from "../types";
import {
  ACTION_LABELS,
  CATEGORY_META,
  PLANNED_CATEGORIES,
  formatTimecode,
  humanCategory,
} from "../utils/format";

interface StudioInspectorProps {
  policy: PolicyRecord | null;
  selectedEvent: EventRecord | null;
  events: EventRecord[];
  mediaFps: number;
  mediaDuration: number;
  onQuickRuleChange: (category: string, patch: Partial<PolicyRule>) => void;
  onReviewEvent: (ev: EventRecord, status: ReviewStatus) => void;
  onBatchReviewEvents: (ids: string[], status: ReviewStatus) => void;
  onEditEventInterval: (ev: EventRecord, startS: number, endS: number) => void;
}

const VISUAL_QUICK_ACTIONS: PolicyAction[] = ["cover_region", "blur_region", "skip_interval"];
const DIALOGUE_QUICK_ACTIONS: PolicyAction[] = ["bleep_audio", "mute_audio", "replace_subtitle"];

export const StudioInspector: React.FC<StudioInspectorProps> = ({
  policy,
  selectedEvent,
  events,
  mediaFps,
  mediaDuration,
  onQuickRuleChange,
  onReviewEvent,
  onBatchReviewEvents,
  onEditEventInterval,
}) => {
  const [showTech, setShowTech] = useState(false);
  const orderedCategories = [
    "nudity_explicit",
    "nudity_partial",
    "kissing",
    "intimacy",
    "profanity",
    "test_marker",
  ].filter((c) => policy && policy.rules[c]);

  const pendingIds = events.filter((e) => e.review_status === "pending").map((e) => e.id);
  const uncertainIds = events
    .filter((e) => e.uncertain && e.review_status === "pending")
    .map((e) => e.id);

  return (
    <aside className="inspector">
      {/* Viewing rules */}
      <section>
        <h2 className="inspector-heading">Viewing rules</h2>

        {policy ? (
          <div>
            {orderedCategories.map((cat) => {
              const rule = policy.rules[cat];
              const meta = CATEGORY_META[cat];
              const isEnabled = rule.action !== "ignore";
              const choices =
                meta?.kind === "dialogue" ? DIALOGUE_QUICK_ACTIONS : VISUAL_QUICK_ACTIONS;

              return (
                <div key={cat} className="rule-row">
                  <label className="veil-switch" style={{ color: "var(--text-ivory)" }}>
                    <input
                      type="checkbox"
                      checked={isEnabled}
                      onChange={(e) => {
                        const nextAction: PolicyAction = e.target.checked
                          ? meta?.kind === "dialogue"
                            ? "mute_audio"
                            : "cover_region"
                          : "ignore";
                        onQuickRuleChange(cat, { action: nextAction });
                      }}
                    />
                    <span className="switch-track">
                      <span className="switch-thumb" />
                    </span>
                    <span>{humanCategory(cat)}</span>
                  </label>

                  <div className="segmented">
                    {choices.map((act) => (
                      <button
                        key={act}
                        className={rule.action === act ? "active" : ""}
                        onClick={() => onQuickRuleChange(cat, { action: act })}
                      >
                        {ACTION_LABELS[act]}
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}

            {/* Honestly marked planned categories (no fake controls) */}
            {PLANNED_CATEGORIES.map((planned) => (
              <div key={planned.id} className="rule-row" style={{ opacity: 0.48 }}>
                <span className="muted" title={planned.note}>
                  {planned.label}
                </span>
                <span className="planned-tag" title={planned.note}>
                  Planned
                </span>
              </div>
            ))}
          </div>
        ) : (
          <p className="muted">Loading viewing rules…</p>
        )}
      </section>

      <div className="inspector-divider" />

      {/* Selected event */}
      <section className="stack" style={{ gap: 12 }}>
        <h2 className="inspector-heading" style={{ marginBottom: 2 }}>
          Selected event
        </h2>

        {selectedEvent ? (
          <div className="stack" style={{ gap: 12 }}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="row" style={{ gap: 8 }}>
                <span
                  style={{
                    width: 11,
                    height: 11,
                    borderRadius: 3,
                    background: selectedEvent.uncertain ? "var(--amber)" : "var(--lilac)",
                    display: "inline-block",
                  }}
                />
                <strong>{humanCategory(selectedEvent.category)}</strong>
              </span>
              <span className="mono muted" style={{ fontSize: 11 }}>
                {Math.round(selectedEvent.confidence * 100)}%
              </span>
            </div>

            <div className="mono muted" style={{ fontSize: 11.5 }}>
              {formatTimecode(selectedEvent.start_s, mediaFps)} –{" "}
              {formatTimecode(selectedEvent.end_s, mediaFps)}
            </div>

            {selectedEvent.uncertain && (
              <div
                className="row"
                style={{
                  gap: 6,
                  padding: "7px 9px",
                  borderRadius: 6,
                  background: "var(--amber-soft)",
                  border: "1px solid var(--amber-border)",
                  color: "#e9b574",
                  fontSize: 11.5,
                }}
              >
                <AlertTriangle size={13} />
                <span>Uncertain: {selectedEvent.uncertainty_reason}</span>
              </div>
            )}

            <div className="row" style={{ gap: 8 }}>
              <label className="field-label" style={{ flex: 1 }}>
                <span>Start (s)</span>
                <input
                  type="number"
                  step={0.1}
                  min={0}
                  max={mediaDuration}
                  defaultValue={selectedEvent.start_s}
                  key={`${selectedEvent.id}-st-${selectedEvent.start_s}`}
                  onBlur={(e) =>
                    onEditEventInterval(
                      selectedEvent,
                      parseFloat(e.target.value) || 0,
                      selectedEvent.end_s,
                    )
                  }
                />
              </label>
              <label className="field-label" style={{ flex: 1 }}>
                <span>End (s)</span>
                <input
                  type="number"
                  step={0.1}
                  min={0}
                  max={mediaDuration}
                  defaultValue={selectedEvent.end_s}
                  key={`${selectedEvent.id}-en-${selectedEvent.end_s}`}
                  onBlur={(e) =>
                    onEditEventInterval(
                      selectedEvent,
                      selectedEvent.start_s,
                      parseFloat(e.target.value) || selectedEvent.end_s,
                    )
                  }
                />
              </label>
            </div>

            <div className="row" style={{ justifyContent: "space-between", fontSize: 12 }}>
              <span className="muted">Review status</span>
              <span className="mono" style={{ textTransform: "capitalize" }}>
                {selectedEvent.review_status}
              </span>
            </div>

            <div className="row" style={{ gap: 8 }}>
              <button
                className={selectedEvent.review_status === "confirmed" ? "btn-lilac" : ""}
                style={{ flex: 1 }}
                onClick={() => onReviewEvent(selectedEvent, "confirmed")}
              >
                <span className="row" style={{ justifyContent: "center", gap: 6 }}>
                  <Check size={13} /> Confirm
                </span>
              </button>
              <button
                className={selectedEvent.review_status === "rejected" ? "btn-danger" : ""}
                style={{ flex: 1 }}
                onClick={() => onReviewEvent(selectedEvent, "rejected")}
              >
                <span className="row" style={{ justifyContent: "center", gap: 6 }}>
                  <X size={13} /> Dismiss
                </span>
              </button>
            </div>

            <button
              className="btn-ghost"
              style={{ padding: "4px 0", textAlign: "left", fontSize: 11.5 }}
              onClick={() => setShowTech((v) => !v)}
            >
              <span className="row" style={{ gap: 4 }}>
                {showTech ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                <span>Technical details</span>
              </span>
            </button>

            {showTech && (
              <div className="dim mono stack" style={{ fontSize: 11, gap: 3 }}>
                <div>Source: {selectedEvent.source_model}</div>
                <div>Raw label: {selectedEvent.raw_label}</div>
                <div>Tracked frames: {selectedEvent.tracked_regions.length}</div>
              </div>
            )}
          </div>
        ) : (
          <div className="stack" style={{ gap: 10 }}>
            <p className="muted" style={{ margin: 0, fontSize: 12 }}>
              Select an event on the timeline to inspect its interval, review status, and filter
              behavior.
            </p>
            {pendingIds.length > 0 && (
              <div className="row" style={{ gap: 6 }}>
                <button
                  style={{ flex: 1, fontSize: 11.5 }}
                  onClick={() => onBatchReviewEvents(pendingIds, "confirmed")}
                >
                  Confirm all ({pendingIds.length})
                </button>
                {uncertainIds.length > 0 && (
                  <button
                    className="btn-danger"
                    style={{ flex: 1, fontSize: 11.5 }}
                    onClick={() => onBatchReviewEvents(uncertainIds, "rejected")}
                  >
                    Dismiss uncertain ({uncertainIds.length})
                  </button>
                )}
              </div>
            )}
          </div>
        )}
      </section>
    </aside>
  );
};
