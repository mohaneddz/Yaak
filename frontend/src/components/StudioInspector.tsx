import React, { useEffect, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  ListChecks,
  PanelRightClose,
  PanelRightOpen,
  SlidersHorizontal,
  Trash2,
  X,
} from "lucide-react";
import type {
  AudioAction,
  EventRecord,
  PolicyAction,
  PolicyRecord,
  PolicyRule,
  ReviewStatus,
  SubtitleAction,
  VisualMethod,
  VisualTarget,
} from "../types";
import {
  ACTION_LABELS,
  AUDIO_ACTION_LABELS,
  SUBTITLE_ACTION_LABELS,
  VISIBLE_CATEGORIES,
  VISUAL_METHOD_LABELS,
  VISUAL_TARGET_LABELS,
  formatShortTime,
  formatTimecode,
  humanCategory,
} from "../utils/format";

interface StudioInspectorProps {
  policies: PolicyRecord[];
  policy: PolicyRecord | null;
  selectedEvent: EventRecord | null;
  events: EventRecord[];
  mediaFps: number;
  mediaDuration: number;
  width: number;
  collapsed: boolean;
  onResizeWidth: (nextWidth: number) => void;
  onToggleCollapse: () => void;
  onSelectPolicy: (policyId: string) => void;
  onQuickRuleChange: (category: string, patch: Partial<PolicyRule>) => void;
  onSelectEvent: (ev: EventRecord) => void;
  onReviewEvent: (ev: EventRecord, status: ReviewStatus) => void;
  onDeleteEvent: (ev: EventRecord) => void;
  onBatchReviewEvents: (ids: string[], status: ReviewStatus) => void;
  onEditEventInterval: (ev: EventRecord, startS: number, endS: number) => void;
  onClearSelection: () => void;
}

const VISUAL_TARGETS: VisualTarget[] = [
  "none",
  "sensitive_regions",
  "entire_body",
  "entire_person",
  "entire_frame",
];

const VISUAL_METHODS: VisualMethod[] = [
  "none",
  "blur",
  "opaque_hide",
  "pixelate",
  "blackout",
  "skip_interval",
];

const AUDIO_ACTIONS: AudioAction[] = ["original", "mute", "bleep"];
const SUBTITLE_ACTIONS: SubtitleAction[] = ["original", "redact", "replace"];
const UNCERTAIN_ACTIONS: PolicyAction[] = [
  "manual_review",
  "ignore",
  "blur_region",
  "cover_region",
  "blur_person",
  "cover_person",
  "obscure_frame",
  "cover_frame",
  "mute_audio",
  "bleep_audio",
  "skip_interval",
];

function summarizeRule(rule: PolicyRule): string {
  if (rule.enabled === false || rule.action === "ignore") return "Allow";
  const parts: string[] = [];
  const vt = rule.visual_target ?? "none";
  const vm = rule.visual_method ?? "none";
  const aa = rule.audio_action ?? "original";
  const sa = rule.subtitle_action ?? "original";

  if (vm === "skip_interval") {
    parts.push("Skip interval");
  } else if (vm !== "none" && vt !== "none") {
    parts.push(`${VISUAL_TARGET_LABELS[vt]} · ${VISUAL_METHOD_LABELS[vm]}`);
  }
  if (aa !== "original") parts.push(AUDIO_ACTION_LABELS[aa]);
  if (sa !== "original") parts.push(SUBTITLE_ACTION_LABELS[sa]);
  if (parts.length === 0) return ACTION_LABELS[rule.action] ?? "Review";
  return parts.join(" + ");
}

export const StudioInspector: React.FC<StudioInspectorProps> = ({
  policies,
  policy,
  selectedEvent,
  events,
  mediaFps,
  mediaDuration,
  width,
  collapsed,
  onResizeWidth,
  onToggleCollapse,
  onSelectPolicy,
  onQuickRuleChange,
  onSelectEvent,
  onReviewEvent,
  onDeleteEvent,
  onBatchReviewEvents,
  onEditEventInterval,
  onClearSelection,
}) => {
  const [activeTab, setActiveTab] = useState<"rules" | "review">("rules");
  const [expandedCats, setExpandedCats] = useState<Record<string, boolean>>({
    nudity_explicit: true,
    revealing_clothing: true,
  });
  const [advAudioCats, setAdvAudioCats] = useState<Record<string, boolean>>({});
  const [showTech, setShowTech] = useState(false);

  useEffect(() => {
    if (selectedEvent) {
      setActiveTab("review");
    }
  }, [selectedEvent?.id]);

  const orderedCategories = VISIBLE_CATEGORIES.filter((c) => policy && policy.rules[c]);
  const pendingEvents = events.filter((e) => e.review_status === "pending");
  const pendingIds = pendingEvents.map((e) => e.id);

  const startResize = (e: React.MouseEvent) => {
    e.preventDefault();
    const startX = e.clientX;
    const startW = width;
    const onMove = (ev: MouseEvent) => {
      const delta = startX - ev.clientX;
      onResizeWidth(Math.max(300, Math.min(620, startW + delta)));
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      document.body.style.cursor = "";
    };
    document.body.style.cursor = "col-resize";
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  if (collapsed) {
    return (
      <div className="inspector-collapsed-rail">
        <button
          type="button"
          className="btn-ghost"
          onClick={onToggleCollapse}
          title="Expand inspector sidebar"
          aria-label="Expand inspector sidebar"
          style={{ padding: 8 }}
        >
          <PanelRightOpen size={16} />
        </button>
        <button
          type="button"
          className="btn-ghost"
          onClick={() => {
            setActiveTab("rules");
            onToggleCollapse();
          }}
          title="Open Viewing Rules"
          style={{ padding: 8 }}
        >
          <SlidersHorizontal size={15} />
        </button>
        <button
          type="button"
          className="btn-ghost"
          onClick={() => {
            setActiveTab("review");
            onToggleCollapse();
          }}
          title={`Open Event Review (${events.length})`}
          style={{ padding: 8, position: "relative" }}
        >
          <ListChecks size={15} />
          {pendingIds.length > 0 && <span className="rail-badge">{pendingIds.length}</span>}
        </button>
      </div>
    );
  }

  return (
    <aside className="inspector-shell" style={{ width }}>
      <div className="inspector-resizer" onMouseDown={startResize} title="Drag to resize sidebar" />

      <div className="inspector-top-bar">
        <div className="inspector-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "rules"}
            className={`inspector-tab ${activeTab === "rules" ? "active" : ""}`}
            onClick={() => setActiveTab("rules")}
          >
            <SlidersHorizontal size={13} />
            <span>Rules</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "review"}
            className={`inspector-tab ${activeTab === "review" ? "active" : ""}`}
            onClick={() => setActiveTab("review")}
          >
            <ListChecks size={13} />
            <span>Event Review</span>
            {events.length > 0 && (
              <span className={`tab-count ${pendingIds.length > 0 ? "pending" : ""}`}>
                {pendingIds.length > 0 ? pendingIds.length : events.length}
              </span>
            )}
          </button>
        </div>

        <button
          type="button"
          className="btn-ghost"
          onClick={onToggleCollapse}
          title="Collapse sidebar"
          aria-label="Collapse sidebar"
          style={{ padding: "5px 6px" }}
        >
          <PanelRightClose size={15} />
        </button>
      </div>

      <div className="inspector-scroll">
        {activeTab === "rules" && (
          <section className="stack" style={{ gap: 12 }}>
            {policies.length > 0 && (
              <div className="row" style={{ justifyContent: "space-between", gap: 8 }}>
                <span className="muted" style={{ fontSize: 11.5 }}>Active profile</span>
                <select
                  value={policy?.id ?? ""}
                  onChange={(e) => onSelectPolicy(e.target.value)}
                  aria-label="Viewing profile"
                  style={{ flex: 1, maxWidth: 230 }}
                >
                  {policies.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </div>
            )}

            {policy ? (
              <div className="stack" style={{ gap: 8 }}>
                {orderedCategories.map((cat) => {
                  const rule = policy.rules[cat];
                  const isProfanity = cat === "profanity";
                  const isNonVerbal = cat === "inappropriate_audio";
                  const isSexualActivity = cat === "sexual_activity";
                  const isVisual = !isProfanity && !isNonVerbal;

                  const isEnabled = rule.enabled !== undefined ? rule.enabled : rule.action !== "ignore";
                  const isOpen = Boolean(expandedCats[cat]);
                  const vt: VisualTarget = rule.visual_target ?? "none";
                  const vm: VisualMethod = rule.visual_method ?? "none";
                  const aa: AudioAction = rule.audio_action ?? "original";
                  const sa: SubtitleAction = rule.subtitle_action ?? "original";

                  const hasMargin = isVisual && vt !== "none" && vt !== "entire_frame" && vm !== "none" && vm !== "blackout" && vm !== "skip_interval";
                  const hasStrength = isVisual && (vm === "blur" || vm === "pixelate");

                  return (
                    <div key={cat} className={`rule-card ${isEnabled ? "enabled" : ""}`}>
                      <div
                        className="rule-card-header"
                        onClick={() => setExpandedCats((prev) => ({ ...prev, [cat]: !prev[cat] }))}
                      >
                        <div className="row" style={{ gap: 8, minWidth: 0, flex: 1 }}>
                          <span className="muted" style={{ display: "inline-flex" }}>
                            {isOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                          </span>
                          <div style={{ minWidth: 0 }}>
                            <div className="rule-card-title">{humanCategory(cat)}</div>
                            <div className="rule-card-summary">{summarizeRule(rule)}</div>
                          </div>
                        </div>

                        <label
                          className="veil-switch"
                          onClick={(e) => e.stopPropagation()}
                          title={isEnabled ? "Disable category filter" : "Enable category filter"}
                        >
                          <input
                            type="checkbox"
                            checked={isEnabled}
                            onChange={(e) => {
                              const on = e.target.checked;
                              if (!on) {
                                onQuickRuleChange(cat, {
                                  enabled: false,
                                  visual_target: "none",
                                  visual_method: "none",
                                  audio_action: "original",
                                  subtitle_action: "original",
                                  action: "ignore",
                                });
                              } else if (isProfanity) {
                                onQuickRuleChange(cat, {
                                  enabled: true,
                                  visual_target: "none",
                                  visual_method: "none",
                                  audio_action: "mute",
                                  subtitle_action: "redact",
                                  action: "mute_audio",
                                });
                              } else if (isNonVerbal) {
                                onQuickRuleChange(cat, {
                                  enabled: true,
                                  visual_target: "none",
                                  visual_method: "none",
                                  audio_action: "mute",
                                  subtitle_action: "original",
                                  action: "mute_audio",
                                });
                              } else {
                                onQuickRuleChange(cat, {
                                  enabled: true,
                                  visual_target:
                                    cat === "kissing" || isSexualActivity || cat === "suggestive_scene"
                                      ? "entire_frame"
                                      : "entire_person",
                                  visual_method: "blur",
                                  audio_action: "original",
                                  subtitle_action: "original",
                                });
                              }
                            }}
                          />
                          <span className="switch-track">
                            <span className="switch-thumb" />
                          </span>
                        </label>
                      </div>

                      {isOpen && (
                        <div className="rule-card-body">
                          <div className="rule-grid">
                            {isVisual && (
                              <>
                                <label className="field-label">
                                  <span>Target</span>
                                  <select
                                    value={vt}
                                    onChange={(e) => {
                                      const nextTarget = e.target.value as VisualTarget;
                                      const nextMethod =
                                        nextTarget !== "none" && vm === "none" ? "blur" : nextTarget === "none" ? "none" : vm;
                                      onQuickRuleChange(cat, {
                                        enabled: true,
                                        visual_target: nextTarget,
                                        visual_method: nextMethod,
                                      });
                                    }}
                                  >
                                    {VISUAL_TARGETS.map((t) => (
                                      <option key={t} value={t}>
                                        {VISUAL_TARGET_LABELS[t]}
                                      </option>
                                    ))}
                                  </select>
                                </label>

                                <label className="field-label">
                                  <span>Method</span>
                                  <select
                                    value={vm}
                                    onChange={(e) => {
                                      const nextMethod = e.target.value as VisualMethod;
                                      const nextTarget =
                                        nextMethod === "skip_interval" || nextMethod === "blackout"
                                          ? "entire_frame"
                                          : nextMethod !== "none" && vt === "none"
                                            ? "entire_person"
                                            : vt;
                                      onQuickRuleChange(cat, {
                                        enabled: nextMethod !== "none" || aa !== "original",
                                        visual_target: nextTarget,
                                        visual_method: nextMethod,
                                      });
                                    }}
                                  >
                                    {VISUAL_METHODS.map((m) => (
                                      <option key={m} value={m}>
                                        {VISUAL_METHOD_LABELS[m]}
                                      </option>
                                    ))}
                                  </select>
                                </label>
                              </>
                            )}

                            {(isProfanity || isNonVerbal || isSexualActivity) && (
                              <label className="field-label">
                                <span>Audio</span>
                                <select
                                  value={aa}
                                  onChange={(e) => {
                                    const nextAudio = e.target.value as AudioAction;
                                    onQuickRuleChange(cat, {
                                      enabled: vm !== "none" || nextAudio !== "original" || sa !== "original",
                                      audio_action: nextAudio,
                                    });
                                  }}
                                >
                                  {AUDIO_ACTIONS.map((a) => (
                                    <option key={a} value={a}>
                                      {AUDIO_ACTION_LABELS[a]}
                                    </option>
                                  ))}
                                </select>
                              </label>
                            )}

                            {isProfanity && (
                              <label className="field-label">
                                <span>Subtitles</span>
                                <select
                                  value={sa}
                                  onChange={(e) => {
                                    const nextSub = e.target.value as SubtitleAction;
                                    onQuickRuleChange(cat, {
                                      enabled: aa !== "original" || nextSub !== "original",
                                      subtitle_action: nextSub,
                                    });
                                  }}
                                >
                                  {SUBTITLE_ACTIONS.map((s) => (
                                    <option key={s} value={s}>
                                      {SUBTITLE_ACTION_LABELS[s]}
                                    </option>
                                  ))}
                                </select>
                              </label>
                            )}
                          </div>

                          <div className="rule-sliders">
                            {hasMargin && (
                              <label className="slider-row">
                                <div className="row" style={{ justifyContent: "space-between" }}>
                                  <span>Spatial margin</span>
                                  <span className="mono">{Math.round((rule.region_margin_pct ?? 0.12) * 100)}%</span>
                                </div>
                                <input
                                  type="range"
                                  min={0}
                                  max={50}
                                  step={2}
                                  value={Math.round((rule.region_margin_pct ?? 0.12) * 100)}
                                  onChange={(e) =>
                                    onQuickRuleChange(cat, {
                                      region_margin_pct: Number(e.target.value) / 100,
                                    })
                                  }
                                />
                              </label>
                            )}

                            {hasStrength && (
                              <label className="slider-row">
                                <div className="row" style={{ justifyContent: "space-between" }}>
                                  <span>{vm === "pixelate" ? "Pixel size" : "Blur intensity"}</span>
                                  <span className="mono">{rule.blur_strength ?? 25}</span>
                                </div>
                                <input
                                  type="range"
                                  min={6}
                                  max={70}
                                  step={2}
                                  value={rule.blur_strength ?? 25}
                                  onChange={(e) =>
                                    onQuickRuleChange(cat, { blur_strength: Number(e.target.value) })
                                  }
                                />
                              </label>
                            )}

                            <label className="slider-row">
                              <div className="row" style={{ justifyContent: "space-between" }}>
                                <span>Temporal padding</span>
                                <span className="mono">{(rule.padding_s ?? 0.15).toFixed(2)}s</span>
                              </div>
                              <input
                                type="range"
                                min={0}
                                max={2.0}
                                step={0.05}
                                value={rule.padding_s ?? 0.15}
                                onChange={(e) =>
                                  onQuickRuleChange(cat, { padding_s: Number(e.target.value) })
                                }
                              />
                            </label>

                            {!isNonVerbal && (
                              <label className="slider-row">
                                <div className="row" style={{ justifyContent: "space-between" }}>
                                  <span>Min confidence</span>
                                  <span className="mono">{Math.round((rule.min_confidence ?? 0.4) * 100)}%</span>
                                </div>
                                <input
                                  type="range"
                                  min={15}
                                  max={95}
                                  step={5}
                                  value={Math.round((rule.min_confidence ?? 0.4) * 100)}
                                  onChange={(e) =>
                                    onQuickRuleChange(cat, { min_confidence: Number(e.target.value) / 100 })
                                  }
                                />
                              </label>
                            )}

                            <label className="field-label" style={{ marginTop: 2 }}>
                              <span>If uncertain</span>
                              <select
                                value={rule.uncertain_action ?? "manual_review"}
                                onChange={(e) =>
                                  onQuickRuleChange(cat, {
                                    uncertain_action: e.target.value as PolicyAction,
                                  })
                                }
                              >
                                {UNCERTAIN_ACTIONS.map((ua) => (
                                  <option key={ua} value={ua}>
                                    {ACTION_LABELS[ua]}
                                  </option>
                                ))}
                              </select>
                            </label>

                            {isVisual && !isSexualActivity && (
                              <div style={{ paddingTop: 4 }}>
                                <button
                                  type="button"
                                  className="btn-ghost"
                                  style={{ padding: "2px 0", fontSize: 11 }}
                                  onClick={() =>
                                    setAdvAudioCats((p) => ({ ...p, [cat]: !p[cat] }))
                                  }
                                >
                                  <span className="row" style={{ gap: 4 }}>
                                    {advAudioCats[cat] ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
                                    <span>Advanced (Audio override)</span>
                                  </span>
                                </button>
                                {advAudioCats[cat] && (
                                  <div className="stack" style={{ gap: 6, marginTop: 6 }}>
                                    <select
                                      value={aa}
                                      onChange={(e) =>
                                        onQuickRuleChange(cat, { audio_action: e.target.value as AudioAction })
                                      }
                                    >
                                      {AUDIO_ACTIONS.map((a) => (
                                        <option key={a} value={a}>
                                          {AUDIO_ACTION_LABELS[a]}
                                        </option>
                                      ))}
                                    </select>
                                    <span className="dim" style={{ fontSize: 10.5 }}>
                                      Mutes/bleeps the entire visual event interval, not only inappropriate sounds.
                                    </span>
                                  </div>
                                )}
                              </div>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="muted">Loading viewing rules…</p>
            )}
          </section>
        )}

        {activeTab === "review" && (
          <section className="stack" style={{ gap: 14 }}>
            {selectedEvent ? (
              <div className="stack" style={{ gap: 12 }}>
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <h2 className="inspector-heading" style={{ margin: 0 }}>
                    Selected event
                  </h2>
                  <button
                    className="btn-ghost"
                    style={{ padding: "2px 4px" }}
                    onClick={onClearSelection}
                    title="Back to event list"
                  >
                    <X size={14} />
                  </button>
                </div>

                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span className="row" style={{ gap: 8 }}>
                    <span
                      className={selectedEvent.review_status === "confirmed" ? "dot-ready" : "dot-pending"}
                    />
                    <strong>{humanCategory(selectedEvent.category)}</strong>
                  </span>
                  <span className="mono muted" style={{ fontSize: 11.5 }}>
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
                      >
                        Confirm scene ({sameSceneIds.length})
                      </button>
                      <button
                        className="btn-danger"
                        style={{ flex: 1, fontSize: 11.5 }}
                        onClick={() => onBatchReviewEvents(sameSceneIds, "rejected")}
                      >
                        Dismiss scene
                      </button>
                    </div>
                  );
                })()}

                <button
                  type="button"
                  className="btn-danger"
                  style={{ fontSize: 11.5 }}
                  onClick={() => onDeleteEvent(selectedEvent)}
                >
                  <span className="row" style={{ justifyContent: "center", gap: 6 }}>
                    <Trash2 size={12} /> Delete Event
                  </span>
                </button>

                <button
                  className="btn-ghost"
                  style={{ padding: "4px 0", textAlign: "left", fontSize: 11.5 }}
                  onClick={() => setShowTech((v) => !v)}
                >
                  <span className="row" style={{ gap: 4 }}>
                    {showTech ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                    <span>Details</span>
                  </span>
                </button>

                {showTech && (
                  <div className="dim mono stack" style={{ fontSize: 11, gap: 3 }}>
                    <div>Source: {selectedEvent.source_model}</div>
                    <div>Label: {selectedEvent.raw_label}</div>
                    <div>Tracked frames: {selectedEvent.tracked_regions.length}</div>
                    {selectedEvent.metadata?.observed_person_frames !== undefined && (
                      <div>
                        Person obs / propagated: {String(selectedEvent.metadata.observed_person_frames)} /{" "}
                        {String(selectedEvent.metadata.propagated_frame_count ?? 0)}
                      </div>
                    )}
                  </div>
                )}

                <div className="inspector-divider" />
              </div>
            ) : null}

            {pendingIds.length > 0 && (
              <div className="stack" style={{ gap: 8 }}>
                <div className="muted" style={{ fontSize: 12 }}>
                  Pending review ({pendingIds.length})
                </div>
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
              </div>
            )}

            {events.length === 0 ? (
              <div className="muted" style={{ fontSize: 12, padding: "18px 4px", textAlign: "center" }}>
                No detected events yet. Click <strong>Analyze Clip</strong> below the viewport.
              </div>
            ) : (
              <div className="stack" style={{ gap: 6 }}>
                <div className="muted" style={{ fontSize: 11.5 }}>
                  Detected events ({events.length})
                </div>
                {events.map((ev) => (
                  <button
                    key={ev.id}
                    type="button"
                    className={`review-event-row ${selectedEvent?.id === ev.id ? "selected" : ""} ${ev.review_status}`}
                    onClick={() => onSelectEvent(ev)}
                  >
                    <div className="row" style={{ justifyContent: "space-between", width: "100%" }}>
                      <span style={{ fontWeight: 500 }}>{humanCategory(ev.category)}</span>
                      <span className="mono dim" style={{ fontSize: 11 }}>
                        {Math.round(ev.confidence * 100)}%
                      </span>
                    </div>
                    <div className="row muted mono" style={{ justifyContent: "space-between", width: "100%", fontSize: 11 }}>
                      <span>
                        {formatShortTime(ev.start_s)} – {formatShortTime(ev.end_s)}
                      </span>
                      <span style={{ textTransform: "capitalize" }}>{ev.review_status}</span>
                    </div>
                  </button>
                ))}
              </div>
            )}
          </section>
        )}
      </div>
    </aside>
  );
};
