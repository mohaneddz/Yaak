import React, { useState } from "react";
import { Check, ChevronDown, ChevronRight, X } from "lucide-react";
import type { EventRecord, PolicyAction, PolicyRecord, PolicyRule, ReviewStatus } from "../types";
import {
  ACTION_LABELS,
  CATEGORY_META,
  VISIBLE_CATEGORIES,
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
  onClearSelection: () => void;
}

const PERSON_VISUAL_ACTIONS: PolicyAction[] = ["blur_region", "cover_person", "skip_interval"];
const SCENE_VISUAL_ACTIONS: PolicyAction[] = ["cover_frame", "obscure_frame", "skip_interval"];
const DIALOGUE_QUICK_ACTIONS: PolicyAction[] = ["bleep_audio", "mute_audio", "replace_subtitle"];
const NONVERBAL_AUDIO_ACTIONS: PolicyAction[] = ["mute_audio", "bleep_audio", "skip_interval"];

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
  onClearSelection,
}) => {
  const [showTech, setShowTech] = useState(false);

  const orderedCategories = VISIBLE_CATEGORIES.filter((c) => policy && policy.rules[c]);
  const pendingIds = events.filter((e) => e.review_status === "pending").map((e) => e.id);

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
                cat === "inappropriate_audio"
                  ? NONVERBAL_AUDIO_ACTIONS
                  : meta?.kind === "dialogue"
                    ? DIALOGUE_QUICK_ACTIONS
                    : cat === "nudity_explicit" || cat === "nudity_partial" || cat === "revealing_clothing"
                      ? PERSON_VISUAL_ACTIONS
                      : SCENE_VISUAL_ACTIONS;

              return (
                <div key={cat} className="rule-row" title={meta?.description}>
                  <label className="veil-switch" style={{ color: "var(--text-ivory)" }}>
                    <input
                      type="checkbox"
                      checked={isEnabled}
                      onChange={(e) => {
                        const nextAction: PolicyAction = e.target.checked
                          ? meta?.kind === "dialogue"
                            ? "mute_audio"
                            : "blur_region"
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
          </div>
        ) : (
          <p className="muted">Loading rules…</p>
        )}
      </section>

      {/* Actionable batch review bar when events await review and none is selected */}
      {!selectedEvent && pendingIds.length > 0 && (
        <>
          <div className="inspector-divider" />
          <section className="stack" style={{ gap: 10 }}>
            <h2 className="inspector-heading" style={{ marginBottom: 0 }}>
              Events to review ({pendingIds.length})
            </h2>
            <div className="row" style={{ gap: 8 }}>
              <button
                className="btn-lilac"
                style={{ flex: 1, fontSize: 12 }}
                onClick={() => onBatchReviewEvents(pendingIds, "confirmed")}
              >
                Confirm all
              </button>
              <button
                className="btn-danger"
                style={{ flex: 1, fontSize: 12 }}
                onClick={() => onBatchReviewEvents(pendingIds, "rejected")}
              >
                Dismiss all
              </button>
            </div>
          </section>
        </>
      )}

      {/* Selected event — hidden until an event is actually selected */}
      {selectedEvent && (
        <>
          <div className="inspector-divider" />
          <section className="stack" style={{ gap: 12 }}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h2 className="inspector-heading" style={{ margin: 0 }}>
                Selected event
              </h2>
              <button
                className="btn-ghost"
                style={{ padding: "2px 4px" }}
                onClick={onClearSelection}
                title="Close event inspector"
              >
                <X size={13} />
              </button>
            </div>

            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="row" style={{ gap: 8 }}>
                <span
                  style={{
                    width: 10,
                    height: 10,
                    borderRadius: 3,
                    background:
                      selectedEvent.review_status === "confirmed" ? "var(--lilac)" : "var(--amber)",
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
              <span className="muted">Status</span>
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

            {(() => {
              const sceneId = selectedEvent.metadata?.scene_id;
              const sameSceneIds = events
                .filter(
                  (e) =>
                    e.category === selectedEvent.category &&
                    (sceneId !== undefined ? e.metadata?.scene_id === sceneId : true),
                )
                .map((e) => e.id);
              if (sameSceneIds.length <= 1) return null;
              return (
                <div className="row" style={{ gap: 6 }}>
                  <button
                    style={{ flex: 1, fontSize: 11.5 }}
                    onClick={() => onBatchReviewEvents(sameSceneIds, "confirmed")}
                    title="Confirm all matching events in this scene/track"
                  >
                    Confirm scene ({sameSceneIds.length})
                  </button>
                  <button
                    className="btn-danger"
                    style={{ flex: 1, fontSize: 11.5 }}
                    onClick={() => onBatchReviewEvents(sameSceneIds, "rejected")}
                    title="Dismiss all matching events in this scene/track"
                  >
                    Dismiss scene
                  </button>
                </div>
              );
            })()}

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
          </section>
        </>
      )}
    </aside>
  );
};
