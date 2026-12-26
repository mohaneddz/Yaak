import React, { useEffect, useState } from "react";
import { ChevronDown, ChevronRight, ShieldCheck, Trash2 } from "lucide-react";
import { api } from "../api";
import type { UnscannedBehavior } from "../components/CinemaViewport";
import { DependencyManager } from "../components/DependencyManager";
import type { AnalysisMode, AppSettings, DetectorInfo, SystemDiagnostics, ViewingProtectionMode } from "../types";
import { formatBytes } from "../utils/format";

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
  fast: "1 fps with non-reference B-frame skipping, no refinement. Fastest triage; may miss <0.5s flashes.",
  balanced:
    "2 fps with non-reference B-frame skipping + 4 fps full-decode refinement around detected/uncertain intervals.",
  thorough:
    "Recommended default — 2 fps full decode (zero skipped B-frames) + 6 fps edge refinement. Minimal extra cost on HEVC with NVDEC.",
  adaptive:
    "2 fps continuous full decode + automatic 8 fps dense bursts around high-motion, uncertain, or suspicious intervals.",
  high_frequency:
    "4 fps full decode (250 ms grid) + 8 fps refinement. Catches 250–400 ms flashes across all phase offsets (~2× compute cost).",
  every_frame:
    "Screens every single decoded video frame without temporal sampling gaps. Highest thoroughness (~3–4× realtime on 1080p).",
  custom: "Manual sample rate override with full decode.",
};

const MODE_LABELS: Record<AnalysisMode, string> = {
  fast: "Fast",
  balanced: "Balanced",
  thorough: "Thorough",
  adaptive: "Adaptive",
  high_frequency: "High-Freq",
  every_frame: "Every Frame",
  custom: "Custom",
};

interface SettingsViewProps {
  detectors: DetectorInfo[];
  settings: AnalysisSettings;
  appSettings: AppSettings;
  health: { version: string; local_only: boolean } | null;
  unscannedBehavior: UnscannedBehavior;
  onChangeUnscannedBehavior: (next: UnscannedBehavior) => void;
  onChangeAppSettings: (patch: Partial<AppSettings>) => void;
  onChangeSettings: (patch: Partial<AnalysisSettings>) => void;
  onAnalysisCacheCleared?: () => void;
  onBackendReady?: () => void;
}

export const SettingsView: React.FC<SettingsViewProps> = ({
  detectors,
  settings,
  appSettings,
  health,
  unscannedBehavior,
  onChangeUnscannedBehavior,
  onChangeAppSettings,
  onChangeSettings,
  onAnalysisCacheCleared,
  onBackendReady,
}) => {
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [diag, setDiag] = useState<SystemDiagnostics | null>(null);
  const [cacheInfo, setCacheInfo] = useState<{
    filtered_cache_bytes: number;
    thumbnails_bytes: number;
    subtitles_bytes: number;
    total_bytes: number;
    analysis_runs_count?: number;
  } | null>(null);
  const [cacheNotice, setCacheNotice] = useState<string | null>(null);
  const [profLangs, setProfLangs] = useState<string[]>(["en", "fr", "ar", "darija"]);
  const [customTermsText, setCustomTermsText] = useState("");
  const [allowedTermsText, setAllowedTermsText] = useState("");
  const [builtinCounts, setBuiltinCounts] = useState<Record<string, number>>({});
  const [inspectLang, setInspectLang] = useState<string | null>(null);
  const [inspectWords, setInspectWords] = useState<string[]>([]);
  const [profSavedMsg, setProfSavedMsg] = useState<string | null>(null);

  useEffect(() => {
    api.diagnostics().then(setDiag).catch(() => {});
    api.cacheSummary().then(setCacheInfo).catch(() => {});
    api
      .getProfanitySettings()
      .then((res) => {
        setProfLangs(res.languages);
        setCustomTermsText(res.custom_terms.join(", "));
        setAllowedTermsText((res.allowed_terms ?? []).join(", "));
        if (res.builtin_counts) setBuiltinCounts(res.builtin_counts);
      })
      .catch(() => {});
  }, []);

  const handleSaveProfanity = async () => {
    const terms = customTermsText
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const allowed = allowedTermsText
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const saved = await api.saveProfanitySettings(profLangs, terms, allowed);
    setProfLangs(saved.languages);
    setCustomTermsText(saved.custom_terms.join(", "));
    setAllowedTermsText((saved.allowed_terms ?? []).join(", "));
    if (saved.builtin_counts) setBuiltinCounts(saved.builtin_counts);
    setProfSavedMsg("Saved");
    window.setTimeout(() => setProfSavedMsg(null), 2000);
  };

  const handleToggleInspectLang = async (lang: string) => {
    if (inspectLang === lang) {
      setInspectLang(null);
      setInspectWords([]);
      return;
    }
    setInspectLang(lang);
    try {
      const res = await api.getProfanityWords(lang);
      setInspectWords(res.words);
    } catch {
      setInspectWords([]);
    }
  };

  const handleFreeMemory = async () => {
    try {
      const res = await api.freeMemory(true);
      setCacheNotice(
        res.unloaded.length > 0
          ? `Unloaded ${res.unloaded.join(", ")} (VRAM: ${res.vram_allocated_mb} MB)`
          : `GPU allocator cache cleared (VRAM: ${res.vram_allocated_mb} MB)`,
      );
      window.setTimeout(() => setCacheNotice(null), 3200);
    } catch {
      // ignore
    }
  };

  const handleClearCache = async () => {
    await api.clearCache();
    const fresh = await api.cacheSummary();
    setCacheInfo(fresh);
    setCacheNotice("Rendered cache cleared");
    window.setTimeout(() => setCacheNotice(null), 2400);
  };

  const handleClearAnalysisCache = async () => {
    const res = await api.clearAnalysisCache(undefined, true);
    const fresh = await api.cacheSummary();
    setCacheInfo(fresh);
    setCacheNotice(`Cleared ${res.deleted_runs} analysis run(s); manual edits preserved`);
    onAnalysisCacheCleared?.();
    window.setTimeout(() => setCacheNotice(null), 3000);
  };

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
            <ShieldCheck size={15} color="var(--lilac)" />
            <span>
              {health
                ? `Loopback-only local backend (v${health.version})`
                : "Backend disconnected"}
            </span>
          </div>
        </div>

        {/* Viewing Protection & Progressive Analysis */}
        <section className="surface-block stack" style={{ gap: 14 }}>
          <div className="row" style={{ justifyContent: "space-between", gap: 12 }}>
            <div>
              <h2 className="serif" style={{ fontSize: 20, margin: 0 }}>
                Viewing Protection
              </h2>
              <p className="muted" style={{ margin: "4px 0 0", fontSize: 12 }}>
                Choose how unscanned footage is handled when opening, seeking, or playing a clip.
              </p>
            </div>
            <div className="segmented" role="group" aria-label="Viewing protection mode">
              {(
                [
                  { id: "unfiltered", label: "Unfiltered preview" },
                  { id: "screen_frame", label: "Screen current frame" },
                  { id: "protected_playback", label: "Protected playback" },
                ] as Array<{ id: ViewingProtectionMode; label: string }>
              ).map((opt) => (
                <button
                  key={opt.id}
                  className={appSettings.viewing_protection_mode === opt.id ? "active" : ""}
                  onClick={() => onChangeAppSettings({ viewing_protection_mode: opt.id })}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="dim" style={{ fontSize: 11.5 }}>
            {appSettings.viewing_protection_mode === "unfiltered" &&
              "Displays original unscanned footage immediately. Once analyzed, flagged intervals are filtered."}
            {appSettings.viewing_protection_mode === "screen_frame" &&
              "Screens the exact frame at the current timestamp on open, seek, and resume before revealing it. Note: single-frame checks do not replace continuous video and audio analysis."}
            {appSettings.viewing_protection_mode === "protected_playback" &&
              "Progressively analyzes upcoming footage ahead of the playhead and conceals video + mutes audio if playback approaches unverified intervals."}
          </div>

          <div
            className="row"
            style={{
              gap: 14,
              flexWrap: "wrap",
              paddingTop: 10,
              borderTop: "1px solid var(--border-subtle)",
            }}
          >
            <label className="field-label" style={{ minWidth: 165 }}>
              <span>Unscanned fallback</span>
              <select
                value={unscannedBehavior}
                onChange={(e) => onChangeUnscannedBehavior(e.target.value as UnscannedBehavior)}
              >
                <option value="show">Show original</option>
                <option value="blur">Blur frame</option>
                <option value="cover">Cover opaque</option>
              </select>
            </label>

            <label className="field-label" style={{ minWidth: 165 }}>
              <span>While screening / pending</span>
              <select
                value={appSettings.pending_behavior}
                onChange={(e) =>
                  onChangeAppSettings({ pending_behavior: e.target.value as AppSettings["pending_behavior"] })
                }
              >
                <option value="blur">Blur frame</option>
                <option value="cover">Cover opaque</option>
                <option value="show">Show original</option>
              </select>
            </label>

            <label className="field-label" style={{ minWidth: 165 }}>
              <span>On low confidence</span>
              <select
                value={appSettings.low_conf_behavior}
                onChange={(e) =>
                  onChangeAppSettings({ low_conf_behavior: e.target.value as AppSettings["low_conf_behavior"] })
                }
              >
                <option value="manual_review">Flag for review</option>
                <option value="blur">Blur conservatively</option>
                <option value="cover">Cover opaque</option>
                <option value="ignore">Allow</option>
              </select>
            </label>

            <label className="field-label" style={{ minWidth: 165 }}>
              <span>On screening error / timeout</span>
              <select
                value={appSettings.error_behavior}
                onChange={(e) =>
                  onChangeAppSettings({ error_behavior: e.target.value as AppSettings["error_behavior"] })
                }
              >
                <option value="cover">Fail closed (Cover)</option>
                <option value="blur">Blur frame</option>
              </select>
            </label>

            <label className="field-label" style={{ minWidth: 150 }}>
              <span>Lookahead window ({appSettings.lookahead_window_s}s)</span>
              <input
                type="range"
                min={15}
                max={60}
                step={5}
                value={appSettings.lookahead_window_s}
                onChange={(e) => onChangeAppSettings({ lookahead_window_s: Number(e.target.value) })}
              />
            </label>
          </div>
        </section>

        {/* Detectors */}
        <section className="surface-block stack" style={{ gap: 12 }}>
          <h2 className="serif" style={{ fontSize: 20, margin: 0 }}>
            Detection Adapters
          </h2>

          {detectors.filter((d) => d.id !== "synthetic_marker" && d.status !== "planned").map((det) => {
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
              {(["fast", "balanced", "thorough", "adaptive", "high_frequency", "every_frame"] as AnalysisMode[]).map((m) => (
                <button
                  key={m}
                  className={settings.analysisMode === m ? "active" : ""}
                  onClick={() =>
                    onChangeSettings({
                      analysisMode: m,
                      sampleFps: m === "fast" ? 1 : m === "high_frequency" ? 4 : m === "every_frame" ? 30 : 2,
                    })
                  }
                >
                  {MODE_LABELS[m]}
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

        {/* Custom Multilingual Profanity Dictionaries */}
        <section className="surface-block stack" style={{ gap: 12 }}>
          <div className="row" style={{ justifyContent: "space-between" }}>
            <h2 className="serif" style={{ fontSize: 20, margin: 0 }}>
              Spoken & Subtitle Profanity Languages
            </h2>
            <button className="btn-lilac" onClick={handleSaveProfanity} style={{ padding: "5px 12px" }}>
              {profSavedMsg ?? "Save Dictionary"}
            </button>
          </div>

          <div className="row" style={{ gap: 16, flexWrap: "wrap" }}>
            {(
              [
                { id: "en", label: "English" },
                { id: "fr", label: "French" },
                { id: "ar", label: "Arabic (MSA)" },
                { id: "darija", label: "Algerian Darija" },
              ] as const
            ).map((lang) => (
              <label key={lang.id} className="veil-switch">
                <input
                  type="checkbox"
                  checked={profLangs.includes(lang.id)}
                  onChange={(e) =>
                    setProfLangs((prev) =>
                      e.target.checked
                        ? Array.from(new Set([...prev, lang.id]))
                        : prev.filter((l) => l !== lang.id),
                    )
                  }
                />
                <span className="switch-track">
                  <span className="switch-thumb" />
                </span>
                <span>
                  {lang.label}
                  {builtinCounts[lang.id] ? ` (${builtinCounts[lang.id]})` : ""}
                </span>
              </label>
            ))}
          </div>

          <label className="field-label">
            <span>Custom blocked words or phrases (comma-separated)</span>
            <input
              type="text"
              placeholder="e.g. customword1, custom phrase"
              value={customTermsText}
              onChange={(e) => setCustomTermsText(e.target.value)}
            />
          </label>

          <label className="field-label">
            <span>Allowlist — ignored words that will never be censored (comma-separated)</span>
            <input
              type="text"
              placeholder="e.g. damn, hell, lookalikeword"
              value={allowedTermsText}
              onChange={(e) => setAllowedTermsText(e.target.value)}
            />
          </label>

          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <span className="muted" style={{ fontSize: 11.5 }}>Inspect built-in dictionary:</span>
            {(["darija", "ar", "fr", "en"] as const).map((lid) => (
              <button
                key={lid}
                type="button"
                className={inspectLang === lid ? "btn-lilac" : ""}
                onClick={() => void handleToggleInspectLang(lid)}
                style={{ fontSize: 11, padding: "3px 9px" }}
              >
                {lid.toUpperCase()} {builtinCounts[lid] ? `(${builtinCounts[lid]})` : ""}
              </button>
            ))}
          </div>

          {inspectLang && (
            <div className="word-chip-grid" title="Built-in dictionary terms (click any language button above to close)">
              {inspectWords.map((w) => (
                <span key={w} className="word-chip">
                  {w}
                </span>
              ))}
            </div>
          )}
        </section>

        {/* Cache Management */}
        {cacheInfo && (
          <section className="surface-block stack" style={{ gap: 10 }}>
            <div className="row" style={{ justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
              <div>
                <h2 className="serif" style={{ fontSize: 20, margin: "0 0 4px" }}>
                  Local Cache Storage
                </h2>
                <div className="muted mono" style={{ fontSize: 12 }}>
                  Analysis runs: {cacheInfo.analysis_runs_count ?? 0} • Strict renders:{" "}
                  {formatBytes(cacheInfo.filtered_cache_bytes)} • Subtitles:{" "}
                  {formatBytes(cacheInfo.subtitles_bytes)} • Total: {formatBytes(cacheInfo.total_bytes)}
                </div>
              </div>
              <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                <button onClick={handleFreeMemory} title="Unload idle AI models and release GPU VRAM while watching">
                  Free Idle GPU Memory
                </button>
                <button onClick={handleClearAnalysisCache} title="Clear cached analysis runs while keeping manual event edits">
                  <span className="row" style={{ gap: 6 }}>
                    <Trash2 size={13} /> Clear Analysis Cache
                  </span>
                </button>
                <button className="btn-danger" onClick={handleClearCache}>
                  <span className="row" style={{ gap: 6 }}>
                    <Trash2 size={13} /> Clear Rendered Cache
                  </span>
                </button>
              </div>
            </div>
            {cacheNotice && <div className="status-pill-subtle" style={{ alignSelf: "flex-start" }}>{cacheNotice}</div>}
          </section>
        )}

        {/* Remote One-by-One Dependency Manager (Standalone Desktop Installer) */}
        <section className="surface-block stack" style={{ gap: 12 }}>
          <DependencyManager onBackendReady={onBackendReady} />
        </section>

        {/* System Diagnostics */}
        {diag && (
          <section className="surface-block stack" style={{ gap: 10 }}>
            <h2 className="serif" style={{ fontSize: 20, margin: 0 }}>
              Local Environment & Dependency Checks
            </h2>
            <div className="stack" style={{ gap: 6 }}>
              {diag.checks.map((c) => (
                <div
                  key={c.name}
                  className="row"
                  style={{
                    justifyContent: "space-between",
                    padding: "6px 0",
                    borderBottom: "1px solid rgba(37, 32, 48, 0.55)",
                  }}
                >
                  <span className="status-dot-label">
                    <span className={c.ok ? "dot-ready" : "dot-pending"} />
                    <strong className="mono">{c.name}</strong>
                  </span>
                  <span className="mono muted" style={{ fontSize: 11.5 }}>
                    {c.detail}
                  </span>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
};
