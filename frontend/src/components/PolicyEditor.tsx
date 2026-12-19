import React from "react";
import type { PolicyAction, PolicyRecord, PolicyRule } from "../types";

const ALL_ACTIONS: { value: PolicyAction; label: string }[] = [
  { value: "ignore", label: "Ignore" },
  { value: "blur_region", label: "Blur Region" },
  { value: "cover_region", label: "Cover Region (Opaque)" },
  { value: "obscure_frame", label: "Obscure Full Frame (Blur)" },
  { value: "cover_frame", label: "Cover Full Frame (Opaque)" },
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
        Policies map detected categories to independent actions (including opaque masking and
        conservative uncertain-event fallbacks) without re-running inference.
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

            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="muted">If uncertain:</span>
              <select
                value={rule.uncertain_action ?? "manual_review"}
                onChange={(e) =>
                  onChangeRule(cat, { uncertain_action: e.target.value as PolicyAction })
                }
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
                  style={{ width: 60 }}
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
                  style={{ width: 58 }}
                  onChange={(e) =>
                    onChangeRule(cat, { padding_s: parseFloat(e.target.value) || 0 })
                  }
                />
              </label>

              <label className="muted">
                Margin (%):{" "}
                <input
                  type="number"
                  min={0}
                  max={60}
                  step={5}
                  value={Math.round((rule.region_margin_pct ?? 0.12) * 100)}
                  style={{ width: 54 }}
                  onChange={(e) =>
                    onChangeRule(cat, {
                      region_margin_pct: Math.max(0, (parseFloat(e.target.value) || 0) / 100),
                    })
                  }
                />
              </label>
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
