import React, { useEffect, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Copy,
  Lock,
  MoreHorizontal,
  Pencil,
  Plus,
  RotateCcw,
  Save,
  Trash2,
  X,
} from "lucide-react";
import { ContextMenu, type ContextMenuItem } from "../components/ContextMenu";
import type {
  AudioAction,
  PolicyRecord,
  PolicyRule,
  SubtitleAction,
  VisualMethod,
  VisualTarget,
} from "../types";
import {
  AUDIO_ACTION_LABELS,
  CATEGORY_META,
  SUBTITLE_ACTION_LABELS,
  VISIBLE_CATEGORIES,
  VISUAL_METHOD_LABELS,
  VISUAL_TARGET_LABELS,
  humanCategory,
} from "../utils/format";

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

interface ProfilesViewProps {
  policies: PolicyRecord[];
  activePolicy: PolicyRecord | null;
  hasUnsavedChanges: boolean;
  saving: boolean;
  onSelectPolicy: (policyId: string) => void;
  onChangeRule: (category: string, patch: Partial<PolicyRule>) => void;
  onToggleConservativeScene?: (enabled: boolean) => void;
  onSavePolicy: () => void;
  onCreateProfile: (name: string) => Promise<void>;
  onDuplicateProfile: (policyId: string) => Promise<void>;
  onRenameProfile: (policyId: string, newName: string) => Promise<void>;
  onDeleteProfile: (policyId: string) => Promise<void>;
  onResetProfile: (policyId: string) => Promise<void>;
}

function showSpatialMargin(vt: VisualTarget, vm: VisualMethod): boolean {
  if (vt === "none" || vt === "entire_frame") return false;
  if (vm === "none" || vm === "blackout" || vm === "skip_interval") return false;
  return true;
}

function showEffectStrength(vm: VisualMethod): boolean {
  return vm === "blur" || vm === "pixelate";
}

export const ProfilesView: React.FC<ProfilesViewProps> = ({
  policies,
  activePolicy,
  hasUnsavedChanges,
  saving,
  onSelectPolicy,
  onChangeRule,
  onToggleConservativeScene,
  onSavePolicy,
  onCreateProfile,
  onDuplicateProfile,
  onRenameProfile,
  onDeleteProfile,
  onResetProfile,
}) => {
  const [overflowPos, setOverflowPos] = useState<{ x: number; y: number } | null>(null);
  const [dialogMode, setDialogMode] = useState<"create" | "rename" | null>(null);
  const [nameInput, setNameInput] = useState("");
  const [nameError, setNameError] = useState<string | null>(null);
  const [advAudioOpen, setAdvAudioOpen] = useState<Record<string, boolean>>({});

  // Ctrl+S shortcut to save active profile
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (activePolicy && !saving) onSavePolicy();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activePolicy, saving, onSavePolicy]);

  const validateName = (raw: string, excludeId?: string): string | null => {
    const clean = raw.trim();
    if (!clean) return "Profile name cannot be empty.";
    const dup = policies.find(
      (p) => p.id !== excludeId && p.name.trim().toLowerCase() === clean.toLowerCase(),
    );
    if (dup) return `A profile named "${clean}" already exists.`;
    return null;
  };

  const handleDialogSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const err = validateName(nameInput, dialogMode === "rename" ? activePolicy?.id : undefined);
    if (err) {
      setNameError(err);
      return;
    }
    setNameError(null);
    if (dialogMode === "create") {
      await onCreateProfile(nameInput.trim());
    } else if (dialogMode === "rename" && activePolicy) {
      await onRenameProfile(activePolicy.id, nameInput.trim());
    }
    setDialogMode(null);
    setNameInput("");
  };

  const overflowItems: ContextMenuItem[] = activePolicy
    ? [
        {
          id: "new",
          label: "New Profile…",
          icon: <Plus size={13} />,
          onSelect: () => {
            setNameInput("");
            setNameError(null);
            setDialogMode("create");
          },
        },
        {
          id: "dup",
          label: "Duplicate Profile",
          icon: <Copy size={13} />,
          onSelect: () => {
            void onDuplicateProfile(activePolicy.id);
          },
        },
        {
          id: "rename",
          label: "Rename Profile…",
          icon: <Pencil size={13} />,
          disabled: Boolean(activePolicy.is_builtin),
          onSelect: () => {
            setNameInput(activePolicy.name);
            setNameError(null);
            setDialogMode("rename");
          },
        },
        {
          id: "reset",
          label: "Reset Preset to Defaults",
          icon: <RotateCcw size={13} />,
          dividerBefore: true,
          disabled: !activePolicy.is_builtin,
          onSelect: () => {
            void onResetProfile(activePolicy.id);
          },
        },
        {
          id: "delete",
          label: "Delete Profile",
          icon: <Trash2 size={13} />,
          danger: true,
          disabled: Boolean(activePolicy.is_builtin),
          onSelect: () => {
            void onDeleteProfile(activePolicy.id);
          },
        },
      ]
    : [];

  return (
    <div className="page-scroll">
      <div className="page-container">
        {/* Single-line Profile Management Header */}
        <div className="page-header" style={{ alignItems: "center" }}>
          <div className="row" style={{ gap: 10 }}>
            <h1 className="page-title" style={{ margin: 0 }}>
              Profiles
            </h1>
            {activePolicy?.is_builtin && (
              <span
                className="preset-lock-pill"
                title="Built-in preset — can be reset to defaults or duplicated into a custom profile"
              >
                <Lock size={10} /> Preset
              </span>
            )}
            {hasUnsavedChanges && (
              <span className="status-pill-subtle" title="Press Ctrl+S or click Save to persist changes">
                Unsaved changes
              </span>
            )}
          </div>

          <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
            <select
              value={activePolicy?.id ?? ""}
              onChange={(e) => onSelectPolicy(e.target.value)}
              aria-label="Select profile"
              style={{ minWidth: 200 }}
            >
              {policies.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>

            <button
              type="button"
              className={hasUnsavedChanges ? "btn-lilac" : ""}
              onClick={onSavePolicy}
              disabled={saving || !activePolicy}
              title="Save profile (Ctrl+S)"
              aria-label="Save profile"
              style={{ padding: "6px 10px" }}
            >
              <span className="row" style={{ gap: 5 }}>
                <Save size={14} />
                <span style={{ fontSize: 12 }}>{saving ? "Saving…" : "Save"}</span>
              </span>
            </button>

            <button
              type="button"
              onClick={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                setOverflowPos({ x: rect.left - 140, y: rect.bottom + 6 });
              }}
              title="Profile actions (New, Duplicate, Rename, Reset, Delete)"
              aria-label="Profile actions"
              style={{ padding: "6px 8px" }}
            >
              <MoreHorizontal size={15} />
            </button>
          </div>
        </div>

        {/* Conservative scene-level protection toggle */}
        {activePolicy && onToggleConservativeScene && (
          <div className="surface-block row" style={{ justifyContent: "space-between", padding: "10px 14px", marginBottom: 10 }}>
            <div>
              <div style={{ fontWeight: 500, fontSize: 13 }}>Conservative scene-level protection</div>
              <div className="muted" style={{ fontSize: 11.5, marginTop: 2 }}>
                Extend confirmed explicit scenes to full shot boundaries to prevent clothing-transition flashes (does not affect ordinary non-explicit scenes).
              </div>
            </div>
            <label className="toggle">
              <input
                type="checkbox"
                checked={Boolean(activePolicy.conservative_scene_protection)}
                onChange={(e) => onToggleConservativeScene(e.target.checked)}
              />
              <span className="toggle-track" />
            </label>
          </div>
        )}

        {/* Context-Sensitive Rules Cards */}
        {activePolicy && (
          <div className="stack" style={{ gap: 10 }}>
            {VISIBLE_CATEGORIES.filter((cat) => activePolicy.rules[cat]).map((cat) => {
              const rule = activePolicy.rules[cat];
              const meta = CATEGORY_META[cat];
              const isProfanity = cat === "profanity";
              const isNonVerbal = cat === "inappropriate_audio";
              const isSexualActivity = cat === "sexual_activity";
              const isVisual = !isProfanity && !isNonVerbal;

              const vt: VisualTarget = rule.visual_target ?? "none";
              const vm: VisualMethod = rule.visual_method ?? "none";
              const aa: AudioAction = rule.audio_action ?? "original";
              const sa: SubtitleAction = rule.subtitle_action ?? "original";
              const isEnabled = rule.enabled !== undefined ? rule.enabled : rule.action !== "ignore";
              const showAdv = Boolean(advAudioOpen[cat]);

              return (
                <div key={cat} className={`surface-block stack ${isEnabled ? "" : "muted"}`} style={{ gap: 12, padding: "14px 16px" }}>
                  <div className="row" style={{ justifyContent: "space-between", gap: 12 }}>
                    <div>
                      <div className="row" style={{ gap: 8 }}>
                        <strong style={{ fontSize: 13.5, color: "var(--text-ivory)" }}>
                          {humanCategory(cat)}
                        </strong>
                        {meta?.experimental && <span className="planned-tag">Experimental</span>}
                      </div>
                      <div className="dim" style={{ fontSize: 11.5, marginTop: 2 }}>
                        {meta?.description}
                      </div>
                    </div>

                    <label className="veil-switch">
                      <input
                        type="checkbox"
                        checked={isEnabled}
                        onChange={(e) => {
                          const on = e.target.checked;
                          if (!on) {
                            onChangeRule(cat, {
                              enabled: false,
                              visual_target: "none",
                              visual_method: "none",
                              audio_action: "original",
                              subtitle_action: "original",
                              action: "ignore",
                            });
                          } else if (isProfanity) {
                            onChangeRule(cat, {
                              enabled: true,
                              visual_target: "none",
                              visual_method: "none",
                              audio_action: "mute",
                              subtitle_action: "redact",
                              action: "mute_audio",
                            });
                          } else if (isNonVerbal) {
                            onChangeRule(cat, {
                              enabled: true,
                              visual_target: "none",
                              visual_method: "none",
                              audio_action: "mute",
                              subtitle_action: "original",
                              action: "mute_audio",
                            });
                          } else {
                            onChangeRule(cat, {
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
                      <span style={{ fontSize: 11.5 }}>{isEnabled ? "Active" : "Off"}</span>
                    </label>
                  </div>

                  {isEnabled && (
                    <>
                      <div className="row" style={{ gap: 12, flexWrap: "wrap", alignItems: "flex-end" }}>
                        {isVisual && (
                          <>
                            <label className="field-label" style={{ minWidth: 155 }}>
                              <span>Target</span>
                              <select
                                value={vt}
                                onChange={(e) => {
                                  const nextT = e.target.value as VisualTarget;
                                  const nextM =
                                    nextT !== "none" && vm === "none" ? "blur" : nextT === "none" ? "none" : vm;
                                  onChangeRule(cat, {
                                    enabled: true,
                                    visual_target: nextT,
                                    visual_method: nextM,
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

                            <label className="field-label" style={{ minWidth: 145 }}>
                              <span>Method</span>
                              <select
                                value={vm}
                                onChange={(e) => {
                                  const nextM = e.target.value as VisualMethod;
                                  const nextT =
                                    nextM === "skip_interval" || nextM === "blackout"
                                      ? "entire_frame"
                                      : nextM !== "none" && vt === "none"
                                        ? "entire_person"
                                        : vt;
                                  onChangeRule(cat, {
                                    enabled: nextM !== "none" || aa !== "original",
                                    visual_target: nextT,
                                    visual_method: nextM,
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

                            {showSpatialMargin(vt, vm) && (
                              <label className="field-label" style={{ width: 96 }}>
                                <span>Margin (%)</span>
                                <input
                                  type="number"
                                  min={0}
                                  max={60}
                                  step={2}
                                  value={Math.round((rule.region_margin_pct ?? 0.12) * 100)}
                                  onChange={(e) =>
                                    onChangeRule(cat, {
                                      region_margin_pct: Math.max(0, (parseFloat(e.target.value) || 0) / 100),
                                    })
                                  }
                                />
                              </label>
                            )}

                            {showEffectStrength(vm) && (
                              <label className="field-label" style={{ width: 108 }}>
                                <span>{vm === "pixelate" ? "Pixel size" : "Blur intensity"}</span>
                                <input
                                  type="number"
                                  min={6}
                                  max={80}
                                  step={2}
                                  value={rule.blur_strength ?? 25}
                                  onChange={(e) =>
                                    onChangeRule(cat, {
                                      blur_strength: parseInt(e.target.value, 10) || 25,
                                    })
                                  }
                                />
                              </label>
                            )}
                          </>
                        )}

                        {(isProfanity || isNonVerbal || isSexualActivity) && (
                          <label className="field-label" style={{ minWidth: 135 }}>
                            <span>Audio</span>
                            <select
                              value={aa}
                              onChange={(e) =>
                                onChangeRule(cat, {
                                  enabled: true,
                                  audio_action: e.target.value as AudioAction,
                                })
                              }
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
                          <label className="field-label" style={{ minWidth: 145 }}>
                            <span>Subtitles</span>
                            <select
                              value={sa}
                              onChange={(e) =>
                                onChangeRule(cat, {
                                  enabled: true,
                                  subtitle_action: e.target.value as SubtitleAction,
                                })
                              }
                            >
                              {SUBTITLE_ACTIONS.map((s) => (
                                <option key={s} value={s}>
                                  {SUBTITLE_ACTION_LABELS[s]}
                                </option>
                              ))}
                            </select>
                          </label>
                        )}

                        <label className="field-label" style={{ width: 104 }}>
                          <span>Padding (s)</span>
                          <input
                            type="number"
                            min={0}
                            max={5}
                            step={0.05}
                            value={rule.padding_s}
                            onChange={(e) =>
                              onChangeRule(cat, { padding_s: parseFloat(e.target.value) || 0 })
                            }
                          />
                        </label>

                        {(isProfanity || isVisual) && (
                          <label className="field-label" style={{ width: 104 }}>
                            <span>Min conf</span>
                            <input
                              type="number"
                              min={0.1}
                              max={0.95}
                              step={0.05}
                              value={rule.min_confidence}
                              onChange={(e) =>
                                onChangeRule(cat, { min_confidence: parseFloat(e.target.value) || 0.35 })
                              }
                            />
                          </label>
                        )}
                      </div>

                      {isVisual && !isSexualActivity && (
                        <div>
                          <button
                            type="button"
                            className="btn-ghost"
                            style={{ padding: "2px 0", fontSize: 11.5 }}
                            onClick={() =>
                              setAdvAudioOpen((prev) => ({ ...prev, [cat]: !prev[cat] }))
                            }
                          >
                            <span className="row" style={{ gap: 4 }}>
                              {showAdv ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                              <span>Advanced audio override</span>
                              {aa !== "original" && <span className="status-pill-subtle">{AUDIO_ACTION_LABELS[aa]}</span>}
                            </span>
                          </button>

                          {showAdv && (
                            <div
                              className="row"
                              style={{
                                marginTop: 8,
                                paddingTop: 8,
                                borderTop: "1px solid var(--border-subtle)",
                                gap: 14,
                              }}
                            >
                              <label className="field-label" style={{ minWidth: 145 }}>
                                <span>Audio during visual event</span>
                                <select
                                  value={aa}
                                  onChange={(e) =>
                                    onChangeRule(cat, { audio_action: e.target.value as AudioAction })
                                  }
                                >
                                  {AUDIO_ACTIONS.map((a) => (
                                    <option key={a} value={a}>
                                      {AUDIO_ACTION_LABELS[a]}
                                    </option>
                                  ))}
                                </select>
                              </label>
                              <p className="dim" style={{ margin: 0, fontSize: 11.5, maxWidth: 420 }}>
                                Affects the entire visual event interval, including ordinary dialogue. Keep
                                set to <strong>Original</strong> unless you intentionally want audio muted
                                throughout this visual category.
                              </p>
                            </div>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {overflowPos && (
        <ContextMenu
          x={overflowPos.x}
          y={overflowPos.y}
          items={overflowItems}
          onClose={() => setOverflowPos(null)}
        />
      )}

      {dialogMode && (
        <div className="modal-backdrop" onClick={() => setDialogMode(null)}>
          <form className="modal-panel" onClick={(e) => e.stopPropagation()} onSubmit={handleDialogSubmit}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h2 className="serif" style={{ fontSize: 21, margin: 0 }}>
                {dialogMode === "create" ? "New Viewing Profile" : "Rename Profile"}
              </h2>
              <button type="button" className="btn-ghost" onClick={() => setDialogMode(null)} style={{ padding: 4 }}>
                <X size={15} />
              </button>
            </div>
            <label className="field-label">
              <span>Profile name</span>
              <input
                type="text"
                autoFocus
                placeholder="e.g. Family Viewing"
                value={nameInput}
                onChange={(e) => {
                  setNameInput(e.target.value);
                  setNameError(null);
                }}
              />
            </label>
            {nameError && <div style={{ color: "var(--state-alert)", fontSize: 12 }}>{nameError}</div>}
            <div className="row" style={{ justifyContent: "flex-end", gap: 8 }}>
              <button type="button" onClick={() => setDialogMode(null)}>
                Cancel
              </button>
              <button type="submit" className="btn-lilac" disabled={saving}>
                {dialogMode === "create" ? "Create Profile" : "Save Name"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
