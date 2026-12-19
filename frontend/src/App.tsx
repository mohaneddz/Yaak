import React, { useEffect, useState } from "react";
import { Check, Download, Film, Play, Shield, Sliders, X } from "lucide-react";
import { api } from "./api";
import { PolicyEditor } from "./components/PolicyEditor";
import { SafePreview } from "./components/SafePreview";
import { Timeline } from "./components/Timeline";
import type {
  AnalysisRunRecord,
  DetectorInfo,
  EditManifest,
  EventRecord,
  ExportResult,
  MediaItem,
  PolicyRecord,
  PolicyRule,
  ReviewStatus,
} from "./types";

type SideTab = "analyze" | "policy" | "export";

export default function App() {
  const [health, setHealth] = useState<{ version: string; local_only: boolean } | null>(null);
  const [detectors, setDetectors] = useState<DetectorInfo[]>([]);
  const [mediaList, setMediaList] = useState<MediaItem[]>([]);
  const [activeMedia, setActiveMedia] = useState<MediaItem | null>(null);
  const [events, setEvents] = useState<EventRecord[]>([]);
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);
  const [policy, setPolicy] = useState<PolicyRecord | null>(null);
  const [manifest, setManifest] = useState<EditManifest | null>(null);
  const [lastRuns, setLastRuns] = useState<AnalysisRunRecord[]>([]);
  const [exportResult, setExportResult] = useState<ExportResult | null>(null);

  const [filePathInput, setFilePathInput] = useState("");
  const [subtitlePathInput, setSubtitlePathInput] = useState("");
  const [selectedDetectors, setSelectedDetectors] = useState<string[]>([
    "nudenet_320n",
    "subtitle_profanity",
  ]);
  const [sampleFps, setSampleFps] = useState(2);
  const [minConfidence, setMinConfidence] = useState(0.35);
  const [forceRerun, setForceRerun] = useState(false);

  const [currentTimeS, setCurrentTimeS] = useState(0);
  const [safeMode, setSafeMode] = useState(true);
  const [sideTab, setSideTab] = useState<SideTab>("analyze");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const [h, d, m, p] = await Promise.all([
          api.health(),
          api.listDetectors(),
          api.listMedia(),
          api.listPolicies(),
        ]);
        setHealth(h);
        setDetectors(d.detectors);
        setMediaList(m);
        if (p.length > 0) setPolicy(p[0]);
        if (m.length > 0) {
          await selectMedia(m[0], p[0]?.id ?? "default");
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to connect to local Veil backend.");
      }
    })();
  }, []);

  const selectMedia = async (item: MediaItem, policyId = policy?.id ?? "default") => {
    setActiveMedia(item);
    setCurrentTimeS(0);
    setSelectedEventId(null);
    setSafeMode(true);
    setExportResult(null);
    const [evs, man] = await Promise.all([
      api.listEvents(item.id),
      api.getManifest(item.id, policyId),
    ]);
    setEvents(evs);
    setManifest(man);
  };

  const refreshManifest = async (mediaId: string, policyId = policy?.id ?? "default") => {
    const man = await api.getManifest(mediaId, policyId);
    setManifest(man);
  };

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!filePathInput.trim()) return;
    setError(null);
    setBusy("Probing media & detecting scenes...");
    try {
      const item = await api.ingestMedia(filePathInput.trim(), subtitlePathInput.trim());
      setMediaList((prev) => [item, ...prev.filter((m) => m.id !== item.id)]);
      await selectMedia(item);
      setFilePathInput("");
      setSubtitlePathInput("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ingestion failed");
    } finally {
      setBusy(null);
    }
  };

  const handleAnalyze = async () => {
    if (!activeMedia) return;
    setError(null);
    setBusy("Running local detectors...");
    try {
      const res = await api.analyzeMedia(activeMedia.id, {
        detector_ids: selectedDetectors,
        sample_fps: sampleFps,
        min_confidence: minConfidence,
        max_gap_s: 1.0,
        pad_s: 0.15,
        respect_scene_boundaries: true,
        force_rerun: forceRerun,
      });
      setLastRuns(res.runs);
      setEvents(res.events);
      await refreshManifest(activeMedia.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setBusy(null);
    }
  };

  const handleReviewStatus = async (ev: EventRecord, status: ReviewStatus) => {
    if (!activeMedia) return;
    setError(null);
    try {
      const updated = await api.updateEvent(ev.id, { review_status: status });
      setEvents((prev) => prev.map((x) => (x.id === updated.id ? updated : x)));
      await refreshManifest(activeMedia.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update event");
    }
  };

  const handlePolicyRuleChange = (category: string, patch: Partial<PolicyRule>) => {
    setPolicy((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        rules: {
          ...prev.rules,
          [category]: { ...prev.rules[category], ...patch },
        },
      };
    });
  };

  const handleSavePolicy = async () => {
    if (!policy) return;
    setError(null);
    setBusy("Saving policy...");
    try {
      const saved = await api.savePolicy(policy.id, policy.name, policy.rules);
      setPolicy(saved);
      if (activeMedia) {
        await refreshManifest(activeMedia.id, saved.id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save policy");
    } finally {
      setBusy(null);
    }
  };

  const handleExport = async () => {
    if (!activeMedia || !policy) return;
    setError(null);
    setBusy("Rendering non-destructive filtered export...");
    try {
      const result = await api.exportMedia(activeMedia.id, policy.id);
      setExportResult(result);
      setManifest(result.manifest);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed");
    } finally {
      setBusy(null);
    }
  };

  const selectedEvent = events.find((e) => e.id === selectedEventId) ?? null;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <Shield size={20} color="#4f8cff" />
          <span>Veil</span>
          <span className="badge ok">
            {health ? `Local-Only v${health.version}` : "Connecting..."}
          </span>
        </div>

        <form className="row" onSubmit={handleIngest} style={{ flex: 1, justifyContent: "flex-end" }}>
          <input
            type="text"
            placeholder="Local video path (e.g. D:\Videos\clip.mp4)"
            value={filePathInput}
            onChange={(e) => setFilePathInput(e.target.value)}
            style={{ width: 300 }}
          />
          <input
            type="text"
            placeholder="Optional subtitle (.srt/.vtt)"
            value={subtitlePathInput}
            onChange={(e) => setSubtitlePathInput(e.target.value)}
            style={{ width: 210 }}
          />
          <button type="submit" className="primary" disabled={!!busy}>
            Ingest Media
          </button>
        </form>
      </header>

      {error && (
        <div style={{ padding: "10px 20px 0" }}>
          <div className="error-box">{error}</div>
        </div>
      )}

      {busy && (
        <div style={{ padding: "10px 20px 0" }}>
          <div className="badge warn">{busy}</div>
        </div>
      )}

      <main className="workspace">
        <div className="stack">
          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">
                <Film size={16} />
                {activeMedia ? activeMedia.filename : "No Media Loaded"}
              </h2>
              {mediaList.length > 0 && (
                <select
                  value={activeMedia?.id ?? ""}
                  onChange={(e) => {
                    const found = mediaList.find((m) => m.id === e.target.value);
                    if (found) selectMedia(found);
                  }}
                >
                  {mediaList.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.filename} ({m.duration_s.toFixed(1)}s)
                    </option>
                  ))}
                </select>
              )}
            </div>

            {activeMedia ? (
              <div className="stack">
                <div className="row muted mono">
                  <span>
                    {activeMedia.width}×{activeMedia.height} @ {activeMedia.fps.toFixed(2)} fps
                  </span>
                  <span>•</span>
                  <span>
                    {activeMedia.video_codec} / {activeMedia.audio_codec ?? "no-audio"}
                  </span>
                  <span>•</span>
                  <span>FP: {activeMedia.fingerprint.slice(0, 12)}</span>
                  {activeMedia.subtitle_path && <span>• Subs attached</span>}
                </div>

                <SafePreview
                  media={activeMedia}
                  currentTimeS={currentTimeS}
                  selectedEvent={selectedEvent}
                  safeMode={safeMode}
                  onToggleSafeMode={() => setSafeMode((v) => !v)}
                  onStepTime={(delta) =>
                    setCurrentTimeS((t) =>
                      Math.max(0, Math.min(activeMedia.duration_s, Number((t + delta).toFixed(3)))),
                    )
                  }
                />

                <Timeline
                  durationS={activeMedia.duration_s}
                  currentTimeS={currentTimeS}
                  events={events}
                  sceneBoundaries={activeMedia.scene_boundaries}
                  manifest={manifest}
                  selectedEventId={selectedEventId}
                  onSeek={setCurrentTimeS}
                  onSelectEvent={(ev) => {
                    setSelectedEventId(ev.id);
                    setCurrentTimeS(Number(((ev.start_s + ev.end_s) / 2).toFixed(3)));
                    setSafeMode(true);
                  }}
                />
              </div>
            ) : (
              <p className="muted">
                Enter a local video path above to probe metadata, detect scene boundaries, and begin
                analysis. Original files are never modified.
              </p>
            )}
          </section>

          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Detected Events ({events.length})</h2>
              <span className="muted">
                Reviewing events updates the manifest immediately without re-running models.
              </span>
            </div>

            {events.length === 0 ? (
              <p className="muted">No events detected yet. Run an analysis pass from the right panel.</p>
            ) : (
              <table className="events-table">
                <thead>
                  <tr>
                    <th>Category</th>
                    <th>Interval</th>
                    <th>Conf</th>
                    <th>Source</th>
                    <th>Status</th>
                    <th>Review</th>
                  </tr>
                </thead>
                <tbody>
                  {events.map((ev) => (
                    <tr
                      key={ev.id}
                      className={selectedEventId === ev.id ? "selected" : ""}
                      onClick={() => {
                        setSelectedEventId(ev.id);
                        setCurrentTimeS(Number(((ev.start_s + ev.end_s) / 2).toFixed(3)));
                        setSafeMode(true);
                      }}
                      style={{ cursor: "pointer" }}
                    >
                      <td>
                        <div className="mono">{ev.category}</div>
                        <div className="muted" style={{ fontSize: 11 }}>
                          {ev.raw_label}
                          {ev.tracked_regions.length > 0
                            ? ` • ${ev.tracked_regions.length} tracked boxes`
                            : ""}
                        </div>
                      </td>
                      <td className="mono">
                        {ev.start_s.toFixed(2)}s – {ev.end_s.toFixed(2)}s
                      </td>
                      <td className="mono">{(ev.confidence * 100).toFixed(0)}%</td>
                      <td className="mono muted">{ev.source_model}</td>
                      <td>
                        <span
                          className={`badge ${
                            ev.review_status === "confirmed"
                              ? "ok"
                              : ev.review_status === "rejected"
                                ? "danger"
                                : "warn"
                          }`}
                        >
                          {ev.review_status}
                        </span>
                      </td>
                      <td onClick={(e) => e.stopPropagation()}>
                        <div className="row" style={{ gap: 4 }}>
                          <button
                            className="ok"
                            title="Confirm event"
                            onClick={() => handleReviewStatus(ev, "confirmed")}
                          >
                            <Check size={13} />
                          </button>
                          <button
                            className="danger"
                            title="Reject false positive"
                            onClick={() => handleReviewStatus(ev, "rejected")}
                          >
                            <X size={13} />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </section>
        </div>

        <aside className="panel stack">
          <div className="tabs">
            <button
              className={sideTab === "analyze" ? "active" : ""}
              onClick={() => setSideTab("analyze")}
            >
              <Play size={13} /> Analyze
            </button>
            <button
              className={sideTab === "policy" ? "active" : ""}
              onClick={() => setSideTab("policy")}
            >
              <Sliders size={13} /> Policy
            </button>
            <button
              className={sideTab === "export" ? "active" : ""}
              onClick={() => setSideTab("export")}
            >
              <Download size={13} /> Export
            </button>
          </div>

          {sideTab === "analyze" && (
            <div className="stack">
              <div className="muted">Select modular detectors to run locally:</div>
              {detectors.map((det) => {
                const disabled = det.status === "planned";
                const checked = selectedDetectors.includes(det.id);
                return (
                  <label
                    key={det.id}
                    className="policy-row"
                    style={{ opacity: disabled ? 0.55 : 1, cursor: disabled ? "not-allowed" : "pointer" }}
                  >
                    <div className="row" style={{ justifyContent: "space-between" }}>
                      <span className="row">
                        <input
                          type="checkbox"
                          disabled={disabled}
                          checked={checked}
                          onChange={(e) => {
                            if (e.target.checked) {
                              setSelectedDetectors((prev) => [...prev, det.id]);
                            } else {
                              setSelectedDetectors((prev) => prev.filter((id) => id !== det.id));
                            }
                          }}
                        />
                        <strong>{det.name}</strong>
                      </span>
                      <span
                        className={`badge ${
                          det.status === "implemented"
                            ? "ok"
                            : det.status === "verification"
                              ? "purple"
                              : "warn"
                        }`}
                      >
                        {det.status}
                      </span>
                    </div>
                    <div className="muted">{det.notes}</div>
                  </label>
                );
              })}

              <div className="row">
                <label className="muted">
                  Sample FPS:{" "}
                  <input
                    type="number"
                    min={0.5}
                    max={15}
                    step={0.5}
                    value={sampleFps}
                    style={{ width: 64 }}
                    onChange={(e) => setSampleFps(parseFloat(e.target.value) || 2)}
                  />
                </label>
                <label className="muted">
                  Min Conf:{" "}
                  <input
                    type="number"
                    min={0.1}
                    max={0.95}
                    step={0.05}
                    value={minConfidence}
                    style={{ width: 64 }}
                    onChange={(e) => setMinConfidence(parseFloat(e.target.value) || 0.35)}
                  />
                </label>
              </div>

              <label className="row muted">
                <input
                  type="checkbox"
                  checked={forceRerun}
                  onChange={(e) => setForceRerun(e.target.checked)}
                />
                Bypass cache (force fresh inference)
              </label>

              <button
                className="primary"
                disabled={!activeMedia || selectedDetectors.length === 0 || !!busy}
                onClick={handleAnalyze}
              >
                Run Analysis
              </button>

              {lastRuns.length > 0 && (
                <div className="policy-row">
                  <strong>Latest Run Summary</strong>
                  {lastRuns.map((r) => (
                    <div key={r.id} className="muted mono">
                      {r.detector_id}: {r.event_count} events •{" "}
                      {r.cached ? "CACHE HIT" : `${r.duration_ms.toFixed(0)} ms (${r.frame_count} frames)`}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {sideTab === "policy" && policy && (
            <PolicyEditor
              policy={policy}
              saving={!!busy}
              onChangeRule={handlePolicyRuleChange}
              onSave={handleSavePolicy}
            />
          )}

          {sideTab === "export" && (
            <div className="stack">
              {manifest ? (
                <div className="policy-row">
                  <strong>Non-Destructive Edit Manifest</strong>
                  <div className="muted mono">Policy: {manifest.policy_name}</div>
                  <div className="muted mono">Visual ops: {manifest.visual_ops.length}</div>
                  <div className="muted mono">Audio ops: {manifest.audio_ops.length}</div>
                  <div className="muted mono">Subtitle ops: {manifest.subtitle_ops.length}</div>
                  <div className="muted mono">Skip intervals: {manifest.skip_intervals.length}</div>
                  <div className="muted mono">
                    Manual review pending: {manifest.manual_review_event_ids.length}
                  </div>
                  <div className="muted mono">
                    Output duration: {manifest.expected_output_duration_s.toFixed(2)}s (from{" "}
                    {manifest.source_duration_s.toFixed(2)}s)
                  </div>
                </div>
              ) : (
                <p className="muted">Load media to preview the compiled edit manifest.</p>
              )}

              <button
                className="primary"
                disabled={!activeMedia || !manifest || !!busy}
                onClick={handleExport}
              >
                Export Filtered Copy
              </button>

              {exportResult && (
                <div className="policy-row">
                  <strong style={{ color: "var(--ok)" }}>Export Complete</strong>
                  <div className="muted mono">Video: {exportResult.output_video_path}</div>
                  {exportResult.output_subtitle_path && (
                    <div className="muted mono">Subs: {exportResult.output_subtitle_path}</div>
                  )}
                  <div className="muted mono">Manifest: {exportResult.manifest_path}</div>
                  <div className="muted mono">
                    Duration: {exportResult.actual_video_duration_s}s (expected{" "}
                    {exportResult.expected_duration_s}s)
                  </div>
                  {exportResult.av_sync_drift_ms !== null && (
                    <div className="muted mono">
                      A/V Sync Drift: {exportResult.av_sync_drift_ms} ms
                    </div>
                  )}
                  <div className="muted mono">Render Time: {exportResult.render_time_s}s</div>
                </div>
              )}
            </div>
          )}
        </aside>
      </main>
    </div>
  );
}
