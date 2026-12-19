import React from "react";
import type { PolicyAction, PolicyRecord, PolicyRule } from "../types";

const ALL_ACTIONS: { value: PolicyAction; label: string }[] = [
  { value: "ignore", label: "Ignore" },
  { value: "blur_region", label: "Blur Region" },
  { value: "cover_region", label: "Cover Region (Solid)" },
  { value: "obscure_frame", label: "Obscure Full Frame" },
  { value: "mute_audio", label: "Mute Audio" },
  { value: "bleep_audio", label: "Bleep Audio (1 kHz)" },
  { value: "replace_subtitle", label: "Replace Subtitle Text" },
  { value: "skip_interval", label: "Skip Interval (Cut)" },
  { value: "manual_review", label: "Request Manual Review" },
];

interface PolicyEditorProps {
  policy: PolicyRecord;
  saving: boolean;
  onChangeRule: (category: string, patch: Partial<PolicyRule>) => void;
  onSave: () => void;
}

export const PolicyEditor: React.FC<PolicyEditorProps> = ({
  policy,
  saving,
  onChangeRule,
  onSave,
}) => {
  const categories = Object.keys(policy.rules);

  return (
    <div className="stack" style={{ gap: 10 }}>
      <p className="muted" style={{ margin: 0 }}>
        Policies map detected categories to independent actions. Saving a policy immediately
        recompiles the edit manifest without re-running AI inference.
      </p>

      {categories.map((cat) => {
        const rule = policy.rules[cat];
        return (
          <div key={cat} className="policy-row">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <strong className="mono">{cat}</strong>
              <select
                value={rule.action}
                onChange={(e) => onChangeRule(cat, { action: e.target.value as PolicyAction })}
              >
                {ALL_ACTIONS.map((a) => (
                  <option key={a.value} value={a.value}>
                    {a.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="row" style={{ gap: 10 }}>
              <label className="muted">
                Min conf:{" "}
                <input
                  type="number"
                  min={0}
                  max={1}
                  step={0.05}
                  value={rule.min_confidence}
                  style={{ width: 64 }}
                  onChange={(e) =>
                    onChangeRule(cat, { min_confidence: parseFloat(e.target.value) || 0 })
                  }
                />
              </label>

              <label className="muted">
                Pad (s):{" "}
                <input
                  type="number"
                  min={0}
                  max={5}
                  step={0.05}
                  value={rule.padding_s}
                  style={{ width: 62 }}
                  onChange={(e) =>
                    onChangeRule(cat, { padding_s: parseFloat(e.target.value) || 0 })
                  }
                />
              </label>

              {(rule.action === "blur_region" || rule.action === "obscure_frame") && (
                <label className="muted">
                  Blur:{" "}
                  <input
                    type="number"
                    min={3}
                    max={80}
                    step={2}
                    value={rule.blur_strength}
                    style={{ width: 56 }}
                    onChange={(e) =>
                      onChangeRule(cat, { blur_strength: parseInt(e.target.value, 10) || 25 })
                    }
                  />
                </label>
              )}
            </div>
          </div>
        );
      })}

      <button className="primary" onClick={onSave} disabled={saving}>
        {saving ? "Saving Policy..." : "Save Policy & Recompile Manifest"}
      </button>
    </div>
  );
};
