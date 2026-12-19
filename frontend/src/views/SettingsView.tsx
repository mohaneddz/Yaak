import React, { useState } from "react";
import { ChevronDown, ChevronRight, ShieldCheck } from "lucide-react";
import type { AnalysisMode, DetectorInfo } from "../types";

export interface AnalysisSettings {
  detectorIds: string[];
  analysisMode: AnalysisMode;
  sampleFps: number;
  minConfidence: number;
  maxGapS: number;
  padS: number;
  regionMarginPct: number;
  respectSceneBoundaries: boolean;
  forceRerun: boolean;
}

const MODE_DESCRIPTIONS: Record<AnalysisMode, string> = {
  fast: "1 fps with non-reference B-frame skipping, no 2nd-pass refinement. Fastest triage; may miss <0.5s flashes.",
  balanced:
    "2 fps with non-reference B-frame skipping + 4 fps full-decode refinement around detected/uncertain intervals and adjacent scene cuts.",
  thorough:
    "Full decode (zero skipped B-frames) + 6 fps edge refinement. Highest recall for short flashes; slowest decode.",
  custom: "Manual sample rate override with full decode.",
};

interface SettingsViewProps {
  detectors: DetectorInfo[];
  settings: AnalysisSettings;
  health: { version: string; local_only: boolean } | null;
  onChangeSettings: (patch: Partial<AnalysisSettings>) => void;
}

export const SettingsView: React.FC<SettingsViewProps> = ({
  detectors,
  settings,
  health,
  onChangeSettings,
}) => {
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const toggleDetector = (id: string, checked: boolean) => {
    const next = checked
      ? Array.from(new Set([...settings.detectorIds, id]))
      : settings.detectorIds.filter((x) => x !== id);
    onChangeSettings({ detectorIds: next });
  };

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h1 className="page-title">Settings</h1>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Detector adapters, verification tools, and advanced analysis parameters.
            </p>
          </div>

          <div className="status-dot-label">
            <ShieldCheck size={15} color="#6fbe91" />
            <span>
              {health
                ? `Loopback-only local backend (v${health.version})`
                : "Backend disconnected"}
            </span>
          </div>
        </div>

        {/* Detectors */}
        <section className="surface-block stack" style={{ gap: 12 }}>
          <h2 className="serif" style={{ fontSize: 20, margin: 0 }}>
            Detection Adapters
          </h2>

          {detectors.map((det) => {
            const isPlanned = det.status === "planned";
            const checked = settings.detectorIds.includes(det.id);
            const open = expandedId === det.id;

            return (
              <div
                key={det.id}
                style={{
                  border: "1px solid var(--border-subtle)",
                  borderRadius: 8,
                  padding: "12px 14px",
                  background: "var(--bg-ink)",
                  opacity: isPlanned ? 0.55 : 1,
                }}
              >
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <label className="veil-switch" style={{ color: "var(--text-ivory)" }}>
                    <input
                      type="checkbox"
                      disabled={isPlanned}
                      checked={checked}
                      onChange={(e) => toggleDetector(det.id, e.target.checked)}
                    />
                    <span className="switch-track">
                      <span className="switch-thumb" />
                    </span>
                    <span style={{ fontWeight: 500 }}>{det.name}</span>
                  </label>

                  <div className="row" style={{ gap: 10 }}>
                    <span className="planned-tag" style={{ textTransform: "capitalize" }}>
                      {det.status}
                    </span>
                    <button
                      className="btn-ghost"
                      style={{ padding: "3px 6px" }}
                      onClick={() => setExpandedId(open ? null : det.id)}
                      title="Technical model details"
                    >
                      {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                    </button>
                  </div>
                </div>

                <p className="muted" style={{ margin: "6px 0 0", fontSize: 12 }}>
                  {det.notes}
                </p>

                {open && (
                  <div
                    className="stack mono muted"
                    style={{
                      marginTop: 10,
                      paddingTop: 10,
                      borderTop: "1px solid var(--border-subtle)",
                      fontSize: 11.5,
                      gap: 4,
                    }}
                  >
                    <div>ID: {det.id}</div>
                    <div>Model version: {det.model_version}</div>
                    <div>License: {det.license}</div>
                    <div>Modality: {det.modality}</div>
                    <div>Providers: {det.providers.join(", ") || "—"}</div>
                    <div>Categories: {det.supported_categories.join(", ")}</div>
                  </div>
                )}
              </div>
            );
          })}
        </section>

        {/* Advanced analysis parameters */}
        <section className="surface-block stack" style={{ gap: 14 }}>
          <div className="row" style={{ justifyContent: "space-between" }}>
            <h2 className="serif" style={{ fontSize: 20, margin: 0 }}>
              Analysis Mode & Parameters
            </h2>

            <div className="segmented" role="group" aria-label="Analysis mode">
              {(["fast", "balanced", "thorough"] as AnalysisMode[]).map((m) => (
                <button
                  key={m}
                  className={settings.analysisMode === m ? "active" : ""}
                  onClick={() =>
                    onChangeSettings({
                      analysisMode: m,
                      sampleFps: m === "fast" ? 1 : 2,
                    })
                  }
                  style={{ textTransform: "capitalize" }}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>

          <p className="muted" style={{ margin: 0, fontSize: 12 }}>
            {MODE_DESCRIPTIONS[settings.analysisMode]}
          </p>

          <div className="row" style={{ gap: 18 }}>
            <label className="field-label">
              <span>Sample rate (FPS)</span>
              <input
                type="number"
                min={0.5}
                max={15}
                step={0.5}
                value={settings.sampleFps}
                style={{ width: 92 }}
                onChange={(e) =>
                  onChangeSettings({ sampleFps: parseFloat(e.target.value) || 2 })
                }
              />
            </label>

            <label className="field-label">
              <span>Min confidence</span>
              <input
                type="number"
                min={0.1}
                max={0.95}
                step={0.05}
                value={settings.minConfidence}
                style={{ width: 92 }}
                onChange={(e) =>
                  onChangeSettings({ minConfidence: parseFloat(e.target.value) || 0.35 })
                }
              />
            </label>

            <label className="field-label">
              <span>Occlusion bridge (s)</span>
              <input
                type="number"
                min={0}
                max={5}
                step={0.1}
                value={settings.maxGapS}
                style={{ width: 92 }}
                onChange={(e) =>
                  onChangeSettings({ maxGapS: parseFloat(e.target.value) || 1.0 })
                }
              />
            </label>

            <label className="field-label">
              <span>Temporal padding (s)</span>
              <input
                type="number"
                min={0}
                max={3}
                step={0.05}
                value={settings.padS}
                style={{ width: 92 }}
                onChange={(e) =>
                  onChangeSettings({ padS: parseFloat(e.target.value) || 0.25 })
                }
              />
            </label>

            <label className="field-label">
              <span>Region margin (%)</span>
              <input
                type="number"
                min={0}
                max={50}
                step={2}
                value={Math.round(settings.regionMarginPct * 100)}
                style={{ width: 92 }}
                onChange={(e) =>
                  onChangeSettings({
                    regionMarginPct: Math.max(0, (parseFloat(e.target.value) || 0) / 100),
                  })
                }
              />
            </label>
          </div>

          <div className="row" style={{ gap: 22 }}>
            <label className="veil-switch">
              <input
                type="checkbox"
                checked={settings.respectSceneBoundaries}
                onChange={(e) =>
                  onChangeSettings({ respectSceneBoundaries: e.target.checked })
                }
              />
              <span className="switch-track">
                <span className="switch-thumb" />
              </span>
              <span>Respect scene cuts during temporal merging</span>
            </label>

            <label className="veil-switch">
              <input
                type="checkbox"
                checked={settings.forceRerun}
                onChange={(e) => onChangeSettings({ forceRerun: e.target.checked })}
              />
              <span className="switch-track">
                <span className="switch-thumb" />
              </span>
              <span>Bypass SQLite analysis cache</span>
            </label>
          </div>
        </section>
      </div>
    </div>
  );
};
