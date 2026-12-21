import React, { useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Download,
  HardDrive,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";

export interface DependencyItem {
  id: string;
  name: string;
  category: string;
  description: string;
  required: boolean;
  recommended: boolean;
  size_label: string;
  source_url: string;
  depends_on: string[];
  status: "installed" | "missing" | "error";
  detail: string;
  installed_path?: string | null;
}

export interface DependenciesOverview {
  runtime_dir: string;
  backend_dir: string;
  data_dir: string;
  has_nvidia_gpu: boolean;
  gpu_name?: string | null;
  core_ready: boolean;
  all_recommended_ready: boolean;
  items: DependencyItem[];
}

interface DepProgressEvent {
  id: string;
  phase: string;
  percent: number | null;
  message: string;
}

interface DependencyManagerProps {
  /** Full-screen onboarding mode shown automatically on first run when Core dependencies are missing. */
  onboarding?: boolean;
  onBackendReady?: () => void;
  onDismissOnboarding?: () => void;
}

export function isTauriDesktop(): boolean {
  return typeof window !== "undefined" && Boolean((window as unknown as Record<string, unknown>).__TAURI_INTERNALS__);
}

export const DependencyManager: React.FC<DependencyManagerProps> = ({
  onboarding = false,
  onBackendReady,
  onDismissOnboarding,
}) => {
  const [overview, setOverview] = useState<DependenciesOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [installingId, setInstallingId] = useState<string | null>(null);
  const [batchRunning, setBatchRunning] = useState(false);
  const [startingBackend, setStartingBackend] = useState(false);
  const [progress, setProgress] = useState<DepProgressEvent | null>(null);
  const [error, setError] = useState<string | null>(null);

  const inDesktop = isTauriDesktop();

  const refresh = async () => {
    if (!inDesktop) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      const res = await invoke<DependenciesOverview>("get_dependencies_status");
      setOverview(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refresh();
    if (!inDesktop) return;
    let unlisten: (() => void) | null = null;
    import("@tauri-apps/api/event")
      .then(({ listen }) =>
        listen<DepProgressEvent>("veil://dep-progress", (ev) => {
          setProgress(ev.payload);
          setInstallingId(ev.payload.id);
        }),
      )
      .then((fn) => {
        unlisten = fn;
      })
      .catch(() => {});
    return () => {
      if (unlisten) unlisten();
    };
  }, [inDesktop]);

  // Expand dependency prerequisites in topological order so clicking Install on ANY item just works
  const resolveInstallChain = (targetIds: string[]): string[] => {
    if (!overview) return targetIds;
    const byId = new Map(overview.items.map((i) => [i.id, i]));
    const ordered: string[] = [];
    const seen = new Set<string>();

    const visit = (id: string) => {
      if (seen.has(id)) return;
      seen.add(id);
      const item = byId.get(id);
      if (item) {
        for (const dep of item.depends_on) {
          const depItem = byId.get(dep);
          if (depItem && depItem.status !== "installed") {
            visit(dep);
          }
        }
      }
      ordered.push(id);
    };

    for (const tid of targetIds) visit(tid);
    return ordered;
  };

  const handleInstallOne = async (id: string, force = false) => {
    if (!inDesktop || batchRunning || installingId) return;
    setError(null);
    const chain = force ? resolveInstallChain([id]) : resolveInstallChain([id]);
    setInstallingId(chain[0]);
    setBatchRunning(chain.length > 1);
    setProgress({ id: chain[0], phase: "downloading", percent: null, message: "Preparing download…" });
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      let updated: DependenciesOverview;
      if (chain.length === 1) {
        updated = await invoke<DependenciesOverview>("install_dependency", { id: chain[0] });
      } else {
        updated = await invoke<DependenciesOverview>("install_dependencies_batch", { ids: chain });
      }
      setOverview(updated);
      if (updated.core_ready && onboarding) {
        await handleStartBackend();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setInstallingId(null);
      setBatchRunning(false);
      setProgress(null);
    }
  };

  const handleInstallGroup = async (mode: "required" | "recommended" | "all") => {
    if (!inDesktop || !overview || batchRunning || installingId) return;
    const targets = overview.items
      .filter((i) => {
        if (i.status === "installed") return false;
        if (mode === "required") return i.required;
        if (mode === "recommended") return i.recommended;
        return true;
      })
      .map((i) => i.id);

    if (targets.length === 0) return;
    const chain = resolveInstallChain(targets);
    setError(null);
    setBatchRunning(true);
    setInstallingId(chain[0]);
    setProgress({ id: chain[0], phase: "downloading", percent: null, message: "Starting remote setup…" });
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      const updated = await invoke<DependenciesOverview>("install_dependencies_batch", { ids: chain });
      setOverview(updated);
      if (updated.core_ready) {
        await handleStartBackend();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setInstallingId(null);
      setBatchRunning(false);
      setProgress(null);
    }
  };

  const handleStartBackend = async () => {
    if (!inDesktop) return;
    setStartingBackend(true);
    setError(null);
    try {
      const { invoke } = await import("@tauri-apps/api/core");
      await invoke<number>("start_or_restart_backend");
      onBackendReady?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStartingBackend(false);
    }
  };

  const counts = useMemo(() => {
    if (!overview) return { installed: 0, total: 0, reqMissing: 0, recMissing: 0, anyMissing: 0 };
    const installed = overview.items.filter((i) => i.status === "installed").length;
    const reqMissing = overview.items.filter((i) => i.required && i.status !== "installed").length;
    const recMissing = overview.items.filter((i) => i.recommended && i.status !== "installed").length;
    const anyMissing = overview.items.length - installed;
    return { installed, total: overview.items.length, reqMissing, recMissing, anyMissing };
  }, [overview]);

  if (!inDesktop) {
    return (
      <div className="surface-block stack" style={{ gap: 8 }}>
        <div className="row" style={{ gap: 8 }}>
          <HardDrive size={15} color="var(--lilac)" />
          <strong style={{ fontSize: 13 }}>Desktop Dependency Manager</strong>
        </div>
        <p className="muted" style={{ margin: 0, fontSize: 12 }}>
          Running in browser dev mode. Remote one-by-one dependency installation is active inside the standalone Yaak desktop executable (`yaak.exe`).
        </p>
      </div>
    );
  }

  return (
    <div className={onboarding ? "page-scroll" : ""}>
      <div className={onboarding ? "page-container stack" : "stack"} style={{ gap: 14 }}>
        {/* Header */}
        <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-start", gap: 12, flexWrap: "wrap" }}>
          <div>
            <h2 className="serif" style={{ fontSize: onboarding ? 26 : 20, margin: 0 }}>
              {onboarding ? "First-Run Local Setup" : "Dependencies & Remote Installer"}
            </h2>
            <p className="muted" style={{ margin: "4px 0 0", fontSize: 12 }}>
              Every runtime component and AI model downloads directly to your PC under{" "}
              <span className="mono">{overview?.runtime_dir ?? "%LOCALAPPDATA%\\Yaak\\runtime"}</span>. Install one by one or in a batch.
            </p>
          </div>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <button type="button" onClick={refresh} disabled={loading || batchRunning || Boolean(installingId)}>
              <span className="row" style={{ gap: 5 }}>
                <RefreshCw size={13} />
                <span>Refresh</span>
              </span>
            </button>
            {overview?.core_ready && (
              <button
                type="button"
                className="btn-lilac"
                onClick={handleStartBackend}
                disabled={startingBackend || batchRunning || Boolean(installingId)}
              >
                <span className="row" style={{ gap: 6 }}>
                  {startingBackend ? <Loader2 size={13} className="spin" /> : <Play size={13} />}
                  <span>{onboarding ? "Launch Yaak Studio" : "Restart Local Engine"}</span>
                </span>
              </button>
            )}
            {onboarding && overview?.core_ready && onDismissOnboarding && (
              <button type="button" onClick={onDismissOnboarding}>
                Continue
              </button>
            )}
          </div>
        </div>

        {/* Hardware & Batch Controls Bar */}
        {overview && (
          <div className="surface-block row" style={{ justifyContent: "space-between", gap: 12, flexWrap: "wrap", padding: "12px 14px" }}>
            <div className="row" style={{ gap: 14, flexWrap: "wrap", fontSize: 12 }}>
              <span className="row" style={{ gap: 6 }}>
                <ShieldCheck size={14} color="var(--lilac)" />
                <strong>
                  {counts.installed}/{counts.total} installed
                </strong>
                <span className="muted">
                  ({overview.core_ready ? "Core engine ready" : `${counts.reqMissing} required missing`})
                </span>
              </span>
              <span className="row muted" style={{ gap: 6 }}>
                <Cpu size={14} color="var(--lilac)" />
                <span>
                  {overview.has_nvidia_gpu
                    ? `NVIDIA GPU detected: ${overview.gpu_name ?? "CUDA"}`
                    : "No NVIDIA GPU detected — CPU fallback wheels will be used"}
                </span>
              </span>
            </div>

            <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
              {counts.reqMissing > 0 && (
                <button
                  type="button"
                  className="btn-lilac"
                  disabled={batchRunning || Boolean(installingId)}
                  onClick={() => handleInstallGroup("required")}
                >
                  <span className="row" style={{ gap: 5 }}>
                    <Download size={13} />
                    <span>Install Core Required ({counts.reqMissing})</span>
                  </span>
                </button>
              )}
              {counts.recMissing > 0 && (
                <button
                  type="button"
                  className={counts.reqMissing === 0 ? "btn-lilac" : ""}
                  disabled={batchRunning || Boolean(installingId)}
                  onClick={() => handleInstallGroup("recommended")}
                >
                  <span className="row" style={{ gap: 5 }}>
                    <Download size={13} />
                    <span>Install Recommended AI ({counts.recMissing})</span>
                  </span>
                </button>
              )}
              {counts.anyMissing > counts.recMissing && (
                <button
                  type="button"
                  disabled={batchRunning || Boolean(installingId)}
                  onClick={() => handleInstallGroup("all")}
                >
                  Install All ({counts.anyMissing})
                </button>
              )}
            </div>
          </div>
        )}

        {/* Live Progress Banner */}
        {progress && (
          <div className="surface-block stack" style={{ gap: 8, borderColor: "var(--lilac-border)" }}>
            <div className="row" style={{ justifyContent: "space-between", fontSize: 12 }}>
              <span className="row" style={{ gap: 7 }}>
                <Loader2 size={14} className="spin" color="var(--lilac)" />
                <strong style={{ color: "var(--lilac-bright)" }}>
                  {overview?.items.find((i) => i.id === progress.id)?.name ?? progress.id}
                </strong>
                <span className="muted">· {progress.phase}</span>
              </span>
              {progress.percent !== null && (
                <span className="mono">{Math.round(progress.percent)}%</span>
              )}
            </div>
            <div className="progress-track">
              <div
                className={`progress-fill ${progress.percent === null ? "indeterminate" : ""}`}
                style={{ width: progress.percent !== null ? `${Math.min(100, Math.max(2, progress.percent))}%` : "40%" }}
              />
            </div>
            <div className="mono muted" style={{ fontSize: 11, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
              {progress.message}
            </div>
          </div>
        )}

        {error && (
          <div className="surface-block" style={{ borderColor: "var(--state-alert-border)", background: "var(--state-alert-bg)", fontSize: 12 }}>
            <strong>Setup error:</strong> {error}
          </div>
        )}

        {/* Itemized One-by-One Dependency List */}
        {loading && !overview ? (
          <div className="surface-block muted row" style={{ gap: 8, padding: 18 }}>
            <Loader2 size={14} className="spin" />
            <span>Inspecting local runtime & cached AI weights…</span>
          </div>
        ) : (
          <div className="stack" style={{ gap: 8 }}>
            {(overview?.items ?? []).map((item, idx) => {
              const isInstalled = item.status === "installed";
              const isActive = installingId === item.id;
              return (
                <div
                  key={item.id}
                  className="surface-block row"
                  style={{
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 14,
                    padding: "12px 14px",
                    borderColor: isActive ? "var(--lilac-border)" : undefined,
                  }}
                >
                  <div className="stack" style={{ gap: 4, flex: 1, minWidth: 0 }}>
                    <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                      <span className="mono muted" style={{ fontSize: 11 }}>
                        {String(idx + 1).padStart(2, "0")}
                      </span>
                      <span
                        className={`dot ${isInstalled ? "ok" : "pending"}`}
                        title={isInstalled ? "Installed" : "Not installed"}
                      />
                      <strong style={{ fontSize: 13 }}>{item.name}</strong>
                      <span className="status-pill-subtle">{item.category}</span>
                      <span className="status-pill-subtle">
                        {item.required ? "Required" : item.recommended ? "Recommended" : "Optional"}
                      </span>
                      <span className="mono muted" style={{ fontSize: 11 }}>
                        {item.size_label}
                      </span>
                    </div>
                    <div className="muted" style={{ fontSize: 11.5 }}>
                      {item.description}
                    </div>
                    <div className="row" style={{ gap: 12, fontSize: 11, flexWrap: "wrap" }}>
                      <span style={{ color: isInstalled ? "var(--lilac)" : "var(--text-dim)" }}>
                        {isInstalled ? "✓ " : "○ "}
                        {item.detail}
                      </span>
                      <span className="mono muted" style={{ fontSize: 10.5 }}>
                        Source: {item.source_url}
                      </span>
                    </div>
                  </div>

                  <div className="row" style={{ gap: 6, flexShrink: 0 }}>
                    {isInstalled ? (
                      <>
                        <span className="row" style={{ gap: 4, fontSize: 11.5, color: "var(--lilac)" }}>
                          <CheckCircle2 size={14} />
                          <span>Ready</span>
                        </span>
                        <button
                          type="button"
                          onClick={() => handleInstallOne(item.id, true)}
                          disabled={batchRunning || Boolean(installingId)}
                          title={`Re-download / repair ${item.name}`}
                          style={{ fontSize: 11, padding: "4px 8px" }}
                        >
                          Reinstall
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className={item.required ? "btn-lilac" : ""}
                        onClick={() => handleInstallOne(item.id)}
                        disabled={batchRunning || Boolean(installingId)}
                        style={{ fontSize: 12, padding: "5px 11px" }}
                      >
                        <span className="row" style={{ gap: 5 }}>
                          {isActive ? <Loader2 size={12} className="spin" /> : <Download size={12} />}
                          <span>{isActive ? "Installing…" : "Download"}</span>
                        </span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
