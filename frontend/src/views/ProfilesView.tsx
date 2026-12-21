import React, { useState } from "react";
import { Plus, Save } from "lucide-react";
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
  saving: boolean;
  onSelectPolicy: (policyId: string) => void;
  onChangeRule: (category: string, patch: Partial<PolicyRule>) => void;
  onSavePolicy: () => void;
  onCreateProfile: (name: string) => void;
}

export const ProfilesView: React.FC<ProfilesViewProps> = ({
  policies,
  activePolicy,
  saving,
  onSelectPolicy,
  onChangeRule,
  onSavePolicy,
  onCreateProfile,
}) => {
  const [newProfileName, setNewProfileName] = useState("");

  const handleCreate = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newProfileName.trim()) return;
    onCreateProfile(newProfileName.trim());
    setNewProfileName("");
  };

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h1 className="page-title">Viewing Profiles</h1>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Configure independent visual target, visual method, audio, subtitle, and padding rules
              per category. Changes recompile the edit manifest immediately without re-running models.
            </p>
          </div>

          <div className="row">
            <select
              value={activePolicy?.id ?? ""}
              onChange={(e) => onSelectPolicy(e.target.value)}
              aria-label="Select profile"
            >
              {policies.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>

            <button className="btn-lilac" onClick={onSavePolicy} disabled={saving || !activePolicy}>
              <span className="row" style={{ gap: 6 }}>
                <Save size={14} /> {saving ? "Saving…" : "Save Profile"}
              </span>
            </button>
          </div>
        </div>

        {activePolicy && (
          <div className="surface-block" style={{ overflowX: "auto" }}>
            <table className="table-clean">
              <thead>
                <tr>
                  <th>Category</th>
                  <th>Target</th>
                  <th>Method</th>
                  <th>Audio</th>
                  <th>Subtitles</th>
                  <th>Pad (s)</th>
                  <th>Margin (%)</th>
                  <th>Strength</th>
                </tr>
              </thead>
              <tbody>
                {VISIBLE_CATEGORIES.filter((cat) => activePolicy.rules[cat]).map((cat) => {
                  const rule = activePolicy.rules[cat];
                  const meta = CATEGORY_META[cat];
                  const vt: VisualTarget = rule.visual_target ?? "none";
                  const vm: VisualMethod = rule.visual_method ?? "none";
                  const aa: AudioAction = rule.audio_action ?? "original";
                  const sa: SubtitleAction = rule.subtitle_action ?? "original";
                  return (
                    <tr key={cat}>
                      <td>
                        <div style={{ fontWeight: 500 }}>
                          {humanCategory(cat)}{" "}
                          {meta?.experimental && <span className="planned-tag">Experimental</span>}
                        </div>
                        <div className="dim" style={{ fontSize: 11.5 }}>
                          {meta?.description ?? cat}
                        </div>
                      </td>
                      <td>
                        <select
                          value={vt}
                          onChange={(e) => {
                            const nextT = e.target.value as VisualTarget;
                            const nextM = nextT !== "none" && vm === "none" ? "blur" : nextT === "none" ? "none" : vm;
                            onChangeRule(cat, {
                              enabled: nextM !== "none" || aa !== "original" || sa !== "original",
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
                      </td>
                      <td>
                        <select
                          value={vm}
                          onChange={(e) => {
                            const nextM = e.target.value as VisualMethod;
                            const nextT =
                              nextM === "skip_interval"
                                ? "entire_frame"
                                : nextM !== "none" && vt === "none"
                                  ? "entire_person"
                                  : vt;
                            onChangeRule(cat, {
                              enabled: nextM !== "none" || aa !== "original" || sa !== "original",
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
                      </td>
                      <td>
                        <select
                          value={aa}
                          onChange={(e) => {
                            const nextA = e.target.value as AudioAction;
                            onChangeRule(cat, {
                              enabled: vm !== "none" || nextA !== "original" || sa !== "original",
                              audio_action: nextA,
                            });
                          }}
                        >
                          {AUDIO_ACTIONS.map((a) => (
                            <option key={a} value={a}>
                              {AUDIO_ACTION_LABELS[a]}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td>
                        <select
                          value={sa}
                          onChange={(e) => {
                            const nextS = e.target.value as SubtitleAction;
                            onChangeRule(cat, {
                              enabled: vm !== "none" || aa !== "original" || nextS !== "original",
                              subtitle_action: nextS,
                            });
                          }}
                        >
                          {SUBTITLE_ACTIONS.map((s) => (
                            <option key={s} value={s}>
                              {SUBTITLE_ACTION_LABELS[s]}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td>
                        <input
                          type="number"
                          min={0}
                          max={5}
                          step={0.05}
                          value={rule.padding_s}
                          style={{ width: 64 }}
                          onChange={(e) =>
                            onChangeRule(cat, { padding_s: parseFloat(e.target.value) || 0 })
                          }
                        />
                      </td>
                      <td>
                        <input
                          type="number"
                          min={0}
                          max={60}
                          step={5}
                          value={Math.round((rule.region_margin_pct ?? 0.12) * 100)}
                          style={{ width: 60 }}
                          onChange={(e) =>
                            onChangeRule(cat, {
                              region_margin_pct: Math.max(
                                0,
                                (parseFloat(e.target.value) || 0) / 100,
                              ),
                            })
                          }
                        />
                      </td>
                      <td>
                        <input
                          type="number"
                          min={6}
                          max={80}
                          step={2}
                          value={rule.blur_strength ?? 25}
                          style={{ width: 60 }}
                          onChange={(e) =>
                            onChangeRule(cat, { blur_strength: parseInt(e.target.value, 10) || 25 })
                          }
                        />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        <form className="surface-block row" onSubmit={handleCreate} style={{ justifyContent: "space-between" }}>
          <div>
            <div style={{ fontWeight: 500 }}>Create a new profile</div>
            <div className="muted" style={{ fontSize: 12 }}>
              Clones the current profile rules under a new name for quick switching in Studio & Watch.
            </div>
          </div>
          <div className="row">
            <input
              type="text"
              placeholder="e.g. Family Viewing"
              value={newProfileName}
              onChange={(e) => setNewProfileName(e.target.value)}
              style={{ width: 220 }}
            />
            <button type="submit" disabled={!newProfileName.trim() || saving}>
              <span className="row" style={{ gap: 6 }}>
                <Plus size={14} /> Create
              </span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
