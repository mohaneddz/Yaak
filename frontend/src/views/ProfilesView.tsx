import React, { useState } from "react";
import { Plus, Save } from "lucide-react";
import type { PolicyAction, PolicyRecord, PolicyRule } from "../types";
import { ACTION_LABELS, CATEGORY_META, PLANNED_CATEGORIES, humanCategory } from "../utils/format";

const ALL_ACTIONS: PolicyAction[] = [
  "ignore",
  "cover_region",
  "blur_region",
  "obscure_frame",
  "cover_frame",
  "mute_audio",
  "bleep_audio",
  "replace_subtitle",
  "skip_interval",
  "manual_review",
];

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
              Map each category to an independent action. Changing rules recompiles the edit
              manifest immediately without re-running detection models.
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
          <div className="surface-block">
            <table className="table-clean">
              <thead>
                <tr>
                  <th>Category</th>
                  <th>Action</th>
                  <th>If Uncertain</th>
                  <th>Min Conf</th>
                  <th>Padding (s)</th>
                  <th>Margin (%)</th>
                </tr>
              </thead>
              <tbody>
                {Object.keys(activePolicy.rules).map((cat) => {
                  const rule = activePolicy.rules[cat];
                  const meta = CATEGORY_META[cat];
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
                          value={rule.action}
                          onChange={(e) =>
                            onChangeRule(cat, { action: e.target.value as PolicyAction })
                          }
                        >
                          {ALL_ACTIONS.map((a) => (
                            <option key={a} value={a}>
                              {ACTION_LABELS[a]}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td>
                        <select
                          value={rule.uncertain_action ?? "manual_review"}
                          onChange={(e) =>
                            onChangeRule(cat, {
                              uncertain_action: e.target.value as PolicyAction,
                            })
                          }
                        >
                          {ALL_ACTIONS.map((a) => (
                            <option key={a} value={a}>
                              {ACTION_LABELS[a]}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td>
                        <input
                          type="number"
                          min={0}
                          max={1}
                          step={0.05}
                          value={rule.min_confidence}
                          style={{ width: 68 }}
                          onChange={(e) =>
                            onChangeRule(cat, {
                              min_confidence: parseFloat(e.target.value) || 0,
                            })
                          }
                        />
                      </td>
                      <td>
                        <input
                          type="number"
                          min={0}
                          max={5}
                          step={0.05}
                          value={rule.padding_s}
                          style={{ width: 68 }}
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
                          style={{ width: 64 }}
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
                    </tr>
                  );
                })}

                {PLANNED_CATEGORIES.map((p) => (
                  <tr key={p.id} style={{ opacity: 0.48 }}>
                    <td>
                      <div>{p.label}</div>
                      <div className="dim" style={{ fontSize: 11.5 }}>
                        {p.note}
                      </div>
                    </td>
                    <td colSpan={5}>
                      <span className="planned-tag">Planned — not yet available</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <form className="surface-block row" onSubmit={handleCreate} style={{ justifyContent: "space-between" }}>
          <div>
            <div style={{ fontWeight: 500 }}>Create a new profile</div>
            <div className="muted" style={{ fontSize: 12 }}>
              Clones the current profile rules under a new name for quick switching in Watch mode.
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
