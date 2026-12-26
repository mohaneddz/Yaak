import React, { useCallback, useEffect, useState } from "react";
import {
  Clapperboard,
  Folder,
  FolderOpen,
  Play,
  Settings,
  Upload,
  Users,
  X,
} from "lucide-react";
import { api } from "./api";
import {
  CinemaViewport,
  type SubtitleCue,
  type UnscannedBehavior,
} from "./components/CinemaViewport";
import {
  DependencyManager,
  isTauriDesktop,
  type DependenciesOverview,
} from "./components/DependencyManager";
import { MultitrackTimeline } from "./components/MultitrackTimeline";
import { StudioInspector } from "./components/StudioInspector";
import { VeilEmblem } from "./components/VeilEmblem";
import { EmptyCinemaArt } from "./components/YaakIllustrations";
import { WindowControls } from "./components/WindowControls";
import type {
  AppSettings,
  CoverageReport,
  DetectorInfo,
  EditManifest,
  EventRecord,
  ExportResult,
  JobStatus,
  MediaItem,
  PolicyRecord,
  PolicyRule,
  ReviewStatus,
} from "./types";
import { LibraryView } from "./views/LibraryView";
import { ProfilesView } from "./views/ProfilesView";
import { type AnalysisSettings, SettingsView } from "./views/SettingsView";
import { WatchView } from "./views/WatchView";

type AppView = "library" | "watch" | "studio" | "profiles" | "settings";

const VIEW_LABELS: Record<AppView, string> = {
  library: "Library",
  watch: "Watch",
  studio: "Studio",
  profiles: "Profiles",
  settings: "Settings",
};

export default function App() {
  const [view, setView] = useState<AppView>("studio");
  const [health, setHealth] = useState<{ version: string; local_only: boolean } | null>(null);
  const [detectors, setDetectors] = useState<DetectorInfo[]>([]);
  const [mediaList, setMediaList] = useState<MediaItem[]>([]);
  const [activeMedia, setActiveMedia] = useState<MediaItem | null>(null);
  const [events, setEvents] = useState<EventRecord[]>([]);
  const [coverageMap, setCoverageMap] = useState<Record<string, CoverageReport>>({});
  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);

  const [policies, setPolicies] = useState<PolicyRecord[]>([]);
  const [activePolicyId, setActivePolicyId] = useState<string>("default");
  const [manifest, setManifest] = useState<EditManifest | null>(null);
  const [exportResult, setExportResult] = useState<ExportResult | null>(null);

  const [analysisSettings, setAnalysisSettings] = useState<AnalysisSettings>({
    detectorIds: ["nudenet_320n", "semantic_temporal_mobileclip2", "subtitle_profanity", "whisper_profanity"],
    analysisMode: "thorough",
    sampleFps: 2,
    minConfidence: 0.35,
    maxGapS: 1.0,
    padS: 0.25,
    regionMarginPct: 0.12,
    respectSceneBoundaries: true,
    forceRerun: false,
  });

  const [currentTimeS, setCurrentTimeS] = useState(0);
  const [waveformPeaks, setWaveformPeaks] = useState<number[]>([]);
  const [subtitleCues, setSubtitleCues] = useState<SubtitleCue[]>([]);
  const [resumeMap, setResumeMap] = useState<Record<string, number>>(() => {
    try {
      return JSON.parse(localStorage.getItem("veil_resume_map") || "{}");
    } catch {
      return {};
    }
  });
  const [unscannedBehavior, setUnscannedBehavior] = useState<UnscannedBehavior>(() => {
    try {
      const saved = localStorage.getItem("veil_unscanned_behavior");
      if (saved === "show" || saved === "blur" || saved === "cover") return saved;
    } catch {
      // ignore
    }
    return "show";
  });
  const handleChangeUnscannedBehavior = (next: UnscannedBehavior) => {
    setUnscannedBehavior(next);
    try {
      localStorage.setItem("veil_unscanned_behavior", next);
    } catch {
      // ignore
    }
  };
  const [appSettings, setAppSettings] = useState<AppSettings>({
    use_cached_analysis: true,
    viewing_protection_mode: "unfiltered",
    pending_behavior: "blur",
    low_conf_behavior: "manual_review",
    error_behavior: "cover",
    lookahead_window_s: 25,
  });
  const handleChangeAppSettings = async (patch: Partial<AppSettings>) => {
    setAppSettings((prev) => ({ ...prev, ...patch }));
    try {
      const saved = await api.saveAppSettings(patch);
      setAppSettings(saved);
    } catch {
      // keep optimistic local state
    }
  };
  const [screeningFirstFrame, setScreeningFirstFrame] = useState(false);
  const [protectedBuffering, setProtectedBuffering] = useState(false);
  const [firstFrameOps, setFirstFrameOps] = useState<EditManifest["visual_ops"]>([]);
  const [profileDirty, setProfileDirty] = useState(false);
  const [safePreview, setSafePreview] = useState(false);
  const [sidebarWidth, setSidebarWidth] = useState<number>(() => {
    try {
      const w = Number(localStorage.getItem("veil_sidebar_width"));
      if (w >= 300 && w <= 620) return w;
    } catch {
      // ignore
    }
    return 390;
  });
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(false);
  const handleResizeSidebar = (nextW: number) => {
    setSidebarWidth(nextW);
    try {
      localStorage.setItem("veil_sidebar_width", String(nextW));
    } catch {
      // ignore
    }
  };
  const [openMediaModal, setOpenMediaModal] = useState(false);
  const [exportModalOpen, setExportModalOpen] = useState(false);
  const [filePathInput, setFilePathInput] = useState("");
  const [subtitlePathInput, setSubtitlePathInput] = useState("");
  const [pickingKind, setPickingKind] = useState<"video" | "subtitle" | null>(null);

  const [busy, setBusy] = useState<string | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobProgress, setJobProgress] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [needsFirstRunSetup, setNeedsFirstRunSetup] = useState(false);
  const [bootstrapNonce, setBootstrapNonce] = useState(0);

  // Poll live backend job progress while an analysis/export job is active
  useEffect(() => {
    if (!activeJobId) {
      setJobProgress(null);
      return;
    }
    let cancelled = false;
    const timer = window.setInterval(async () => {
      try {
        const info = await api.getJob(activeJobId);
        if (!cancelled) setJobProgress(info);
      } catch {
        // ignore transient 404 before job registers
      }
    }, 600);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeJobId]);

  const activePolicy = policies.find((p) => p.id === activePolicyId) ?? policies[0] ?? null;
  const activeCoverage = activeMedia ? coverageMap[activeMedia.id] ?? null : null;

  const triggerProtectionAt = useCallback(
    async (
      item: MediaItem,
      targetTimeS: number,
      policyId: string,
      mode = appSettings.viewing_protection_mode,
      windowS = appSettings.lookahead_window_s,
    ) => {
      if (mode === "unfiltered") return;
      const cov = coverageMap[item.id];
      const alreadyCovered =
        cov?.fully_analyzed ||
        cov?.analyzed_intervals.some((iv) => targetTimeS >= iv.start_s && targetTimeS <= iv.end_s);
      if (alreadyCovered) {
        setScreeningFirstFrame(false);
        setProtectedBuffering(false);
        return;
      }

      if (mode === "screen_frame") {
        setScreeningFirstFrame(true);
        try {
          const res = await api.screenFrame(item.id, targetTimeS, policyId);
          setFirstFrameOps(res.visual_ops ?? []);
        } catch {
          setFirstFrameOps([]);
        } finally {
          setScreeningFirstFrame(false);
        }
      } else if (mode === "protected_playback") {
        setProtectedBuffering(true);
        try {
          const res = await api.startLookahead(item.id, {
            position_s: targetTimeS,
            window_s: windowS,
            continue_background: true,
            sample_fps: analysisSettings.sampleFps || 2.0,
          });
          setCoverageMap((prev) => ({ ...prev, [item.id]: res.coverage }));
          if (res.safe_to_play) {
            setProtectedBuffering(false);
          }
        } catch {
          // stay fail-closed until lookahead succeeds
        }
      }
    },
    [appSettings.viewing_protection_mode, appSettings.lookahead_window_s, coverageMap, analysisSettings.sampleFps],
  );

  // Poll progressive lookahead status while Protected Playback is buffering or analyzing ahead
  useEffect(() => {
    if (!activeMedia || appSettings.viewing_protection_mode !== "protected_playback") {
      setProtectedBuffering(false);
      return;
    }
    const cov = coverageMap[activeMedia.id];
    if (cov?.fully_analyzed) {
      setProtectedBuffering(false);
      return;
    }
    let cancelled = false;
    const timer = window.setInterval(async () => {
      try {
        const st = await api.getLookaheadStatus(activeMedia.id, currentTimeS, 4.0);
        if (cancelled) return;
        setCoverageMap((prev) => ({ ...prev, [activeMedia.id]: st.coverage }));
        setProtectedBuffering(!st.safe_to_play);
        if (st.safe_to_play) {
          const [evs, man] = await Promise.all([
            api.listEvents(activeMedia.id),
            api.getManifest(activeMedia.id, activePolicyId),
          ]);
          if (!cancelled) {
            setEvents(evs);
            setManifest(man);
          }
        }
      } catch {
        // ignore transient poll errors
      }
    }, 800);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeMedia, appSettings.viewing_protection_mode, currentTimeS, activePolicyId, coverageMap]);

  const loadMediaContext = useCallback(
    async (item: MediaItem, policyId: string, protectionMode = appSettings.viewing_protection_mode) => {
      setActiveMedia(item);
      setCurrentTimeS(0);
      setSelectedEventId(null);
      setExportResult(null);
      setWaveformPeaks([]);
      setSubtitleCues([]);
      setFirstFrameOps([]);
      if (protectionMode === "screen_frame") setScreeningFirstFrame(true);
      if (protectionMode === "protected_playback") setProtectedBuffering(true);
      const [evs, man, cov, wf, subs] = await Promise.all([
        api.listEvents(item.id),
        api.getManifest(item.id, policyId),
        api.getCoverage(item.id),
        api.getWaveform(item.id).catch(() => ({ has_audio: false, peaks: [] })),
        api.getSubtitles(item.id, policyId).catch(() => ({ has_subtitles: false, cues: [] })),
      ]);
      setEvents(evs);
      setManifest(man);
      setCoverageMap((prev) => ({ ...prev, [item.id]: cov }));
      setWaveformPeaks(wf.peaks);
      setSubtitleCues(subs.cues);

      if (protectionMode !== "unfiltered") {
        if (cov.fully_analyzed) {
          setScreeningFirstFrame(false);
          setProtectedBuffering(false);
        } else if (protectionMode === "screen_frame") {
          api
            .screenFrame(item.id, 0.0, policyId)
            .then((res) => setFirstFrameOps(res.visual_ops ?? []))
            .catch(() => setFirstFrameOps([]))
            .finally(() => setScreeningFirstFrame(false));
        } else if (protectionMode === "protected_playback") {
          api
            .startLookahead(item.id, {
              position_s: 0.0,
              window_s: appSettings.lookahead_window_s,
              continue_background: true,
              sample_fps: analysisSettings.sampleFps || 2.0,
            })
            .then((res) => {
              setCoverageMap((prev) => ({ ...prev, [item.id]: res.coverage }));
              setProtectedBuffering(!res.safe_to_play);
            })
            .catch(() => {});
        }
      }
    },
    [appSettings.viewing_protection_mode, appSettings.lookahead_window_s, analysisSettings.sampleFps],
  );

  // Initial bootstrap with automatic First-Run Setup detection on clean desktop installs
  useEffect(() => {
    let cancelled = false;
    (async () => {
      if (isTauriDesktop()) {
        try {
          const { invoke } = await import("@tauri-apps/api/core");
          const depStatus = await invoke<DependenciesOverview>("get_dependencies_status");
          if (cancelled) return;
          if (!depStatus.core_ready) {
            setNeedsFirstRunSetup(true);
            setError(null);
            return;
          }
          setNeedsFirstRunSetup(false);
        } catch {
          // fall through to health check
        }
      }

      let lastErr: unknown = null;
      // Wait for /api/health first so we don't spam 5 proxy requests per tick while uvicorn warms up
      let healthy: Awaited<ReturnType<typeof api.health>> | null = null;
      for (let attempt = 0; attempt < 25; attempt++) {
        if (cancelled) return;
        try {
          healthy = await api.health();
          break;
        } catch (err) {
          lastErr = err;
          await new Promise((r) => window.setTimeout(r, 350));
        }
      }
      if (healthy && !cancelled) {
        try {
          const [d, m, p, appCfg] = await Promise.all([
            api.listDetectors(),
            api.listMedia(),
            api.listPolicies(),
            api.getAppSettings().catch(() => null),
          ]);
          if (cancelled) return;
          setError(null);
          setNeedsFirstRunSetup(false);
          setHealth(healthy);
          setDetectors(d.detectors);
          setMediaList(m);
          setPolicies(p);
          if (appCfg) setAppSettings(appCfg);
          const defPolicyId = p[0]?.id ?? "default";
          setActivePolicyId(defPolicyId);

          const availReal = d.detectors
            .filter(
              (det) =>
                det.status !== "planned" &&
                det.id !== "synthetic_marker" &&
                det.id !== "clap_ipa_kws" &&
                det.id !== "clip_context_vitb32",
            )
            .map((det) => det.id);
          if (availReal.length > 0) {
            setAnalysisSettings((prev) => ({ ...prev, detectorIds: availReal }));
          }

          if (m.length > 0) {
            const covPairs = await Promise.all(
              m.map(async (item) => [item.id, await api.getCoverage(item.id)] as const),
            );
            if (!cancelled) setCoverageMap(Object.fromEntries(covPairs));
          }
          return;
        } catch (err) {
          lastErr = err;
        }
      }
      if (!cancelled) {
        if (isTauriDesktop()) setNeedsFirstRunSetup(true);
        setError(lastErr instanceof Error ? lastErr.message : "Failed to reach local Yaak backend.");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [loadMediaContext, bootstrapNonce]);

  const refreshManifest = useCallback(
    async (mediaId: string, policyId = activePolicyId) => {
      const [man, cov, subs] = await Promise.all([
        api.getManifest(mediaId, policyId),
        api.getCoverage(mediaId),
        api.getSubtitles(mediaId, policyId).catch(() => ({ has_subtitles: false, cues: [] })),
      ]);
      setManifest(man);
      setCoverageMap((prev) => ({ ...prev, [mediaId]: cov }));
      setSubtitleCues(subs.cues);
    },
    [activePolicyId],
  );

  const jumpToAdjacentEvent = useCallback(
    (dir: -1 | 1) => {
      if (events.length === 0) return;
      const ordered = [...events].sort((a, b) => a.start_s - b.start_s);
      const target =
        dir > 0
          ? ordered.find((e) => e.start_s > currentTimeS + 0.05) ?? ordered[0]
          : [...ordered].reverse().find((e) => e.start_s < currentTimeS - 0.05) ??
            ordered[ordered.length - 1];
      if (target) {
        setSelectedEventId(target.id);
        setCurrentTimeS(Number(((target.start_s + target.end_s) / 2).toFixed(3)));
      }
    },
    [events, currentTimeS],
  );

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") {
        if (e.key === "Escape") {
          setOpenMediaModal(false);
          setExportModalOpen(false);
        }
        return;
      }
      if (e.key === "Escape") {
        setOpenMediaModal(false);
        setExportModalOpen(false);
      } else if (e.key === "1") setView("library");
      else if (e.key === "2") setView("watch");
      else if (e.key === "3") setView("studio");
      else if (e.key === "4") setView("profiles");
      else if (e.key === "5") setView("settings");
      else if (e.key === "[") jumpToAdjacentEvent(-1);
      else if (e.key === "]") jumpToAdjacentEvent(1);
      else if (e.key.toLowerCase() === "s") setSafePreview((v) => !v);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [jumpToAdjacentEvent]);

  const handleBrowse = async (kind: "video" | "subtitle") => {
    setError(null);
    setPickingKind(kind);
    try {
      const res = await api.pickLocalFile(kind);
      if (res.path) {
        if (kind === "video") setFilePathInput(res.path);
        else setSubtitlePathInput(res.path);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not open file picker");
    } finally {
      setPickingKind(null);
    }
  };

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!filePathInput.trim()) return;
    setError(null);
    setBusy("Probing local media and scene cuts…");
    try {
      const item = await api.ingestMedia(filePathInput.trim(), subtitlePathInput.trim());
      setMediaList((prev) => [item, ...prev.filter((m) => m.id !== item.id)]);
      await loadMediaContext(item, activePolicyId, appSettings.viewing_protection_mode);
      setFilePathInput("");
      setSubtitlePathInput("");
      setOpenMediaModal(false);
      setView("studio");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Media ingestion failed");
    } finally {
      setBusy(null);
    }
  };

  const handleAnalyze = async () => {
    if (!activeMedia) return;
    setError(null);
    const jid = crypto.randomUUID();
    setActiveJobId(jid);
    setBusy("Analyzing clip locally…");
    try {
      const res = await api.analyzeMedia(activeMedia.id, {
        detector_ids: analysisSettings.detectorIds,
        analysis_mode: analysisSettings.analysisMode,
        sample_fps: analysisSettings.sampleFps,
        min_confidence: analysisSettings.minConfidence,
        max_gap_s: analysisSettings.maxGapS,
        pad_s: analysisSettings.padS,
        region_margin_pct: analysisSettings.regionMarginPct,
        respect_scene_boundaries: analysisSettings.respectSceneBoundaries,
        force_rerun: !appSettings.use_cached_analysis || analysisSettings.forceRerun,
        use_cache: appSettings.use_cached_analysis,
        job_id: jid,
      });
      setEvents(res.events);
      setFirstFrameOps([]);
      setScreeningFirstFrame(false);
      setCoverageMap((prev) => ({ ...prev, [activeMedia.id]: res.coverage }));
      const refreshedList = await api.listMedia().catch(() => null);
      if (refreshedList) {
        setMediaList(refreshedList);
        const updated = refreshedList.find((m) => m.id === activeMedia.id);
        if (updated) setActiveMedia(updated);
      }
      await refreshManifest(activeMedia.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setActiveJobId(null);
      setBusy(null);
    }
  };

  const handleCancelJob = async () => {
    if (!activeJobId) return;
    try {
      await api.cancelJob(activeJobId);
      setBusy("Cancelling job…");
    } catch {
      // ignore
    }
  };

  const handleQuickRuleChange = async (category: string, patch: Partial<PolicyRule>) => {
    if (!activePolicy) return;
    const prevRule = activePolicy.rules[category];
    const nextRule: PolicyRule = { ...prevRule, ...patch };
    const nextRules: Record<string, PolicyRule> = {
      ...activePolicy.rules,
      [category]: nextRule,
    };
    setPolicies((prev) =>
      prev.map((p) => (p.id === activePolicy.id ? { ...p, rules: nextRules } : p)),
    );
    try {
      const saved = await api.savePolicy(
        activePolicy.id,
        activePolicy.name,
        nextRules,
        activePolicy.conservative_scene_protection,
      );
      setPolicies((prev) => prev.map((p) => (p.id === saved.id ? saved : p)));
      if (activeMedia) await refreshManifest(activeMedia.id, saved.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update viewing rule");
    }
  };

  const handleProfileRuleChange = (category: string, patch: Partial<PolicyRule>) => {
    if (!activePolicy) return;
    setProfileDirty(true);
    setPolicies((prev) =>
      prev.map((p) =>
        p.id === activePolicy.id
          ? { ...p, rules: { ...p.rules, [category]: { ...p.rules[category], ...patch } } }
          : p,
      ),
    );
  };

  const handleSaveProfile = async () => {
    if (!activePolicy) return;
    setError(null);
    setBusy("Saving profile…");
    try {
      const saved = await api.savePolicy(
        activePolicy.id,
        activePolicy.name,
        activePolicy.rules,
        activePolicy.conservative_scene_protection,
      );
      setPolicies((prev) => prev.map((p) => (p.id === saved.id ? saved : p)));
      setProfileDirty(false);
      if (activeMedia) await refreshManifest(activeMedia.id, saved.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save profile");
    } finally {
      setBusy(null);
    }
  };

  const handleCreateProfile = async (name: string) => {
    setError(null);
    setBusy("Creating profile…");
    try {
      const created = await api.createPolicy(name, activePolicy?.id ?? "default");
      setPolicies((prev) => [...prev.filter((p) => p.id !== created.id), created]);
      setActivePolicyId(created.id);
      setProfileDirty(false);
      if (activeMedia) await refreshManifest(activeMedia.id, created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create profile");
    } finally {
      setBusy(null);
    }
  };

  const handleDuplicateProfile = async (policyId: string) => {
    setError(null);
    setBusy("Duplicating profile…");
    try {
      const dup = await api.duplicatePolicy(policyId);
      setPolicies((prev) => [...prev, dup]);
      setActivePolicyId(dup.id);
      setProfileDirty(false);
      if (activeMedia) await refreshManifest(activeMedia.id, dup.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to duplicate profile");
    } finally {
      setBusy(null);
    }
  };

  const handleRenameProfile = async (policyId: string, newName: string) => {
    setError(null);
    setBusy("Renaming profile…");
    try {
      const renamed = await api.renamePolicy(policyId, newName);
      setPolicies((prev) => prev.map((p) => (p.id === renamed.id ? renamed : p)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to rename profile");
    } finally {
      setBusy(null);
    }
  };

  const handleDeleteProfile = async (policyId: string) => {
    setError(null);
    setBusy("Deleting profile…");
    try {
      await api.deletePolicy(policyId);
      const remaining = policies.filter((p) => p.id !== policyId);
      setPolicies(remaining);
      const fallbackId = remaining[0]?.id ?? "default";
      setActivePolicyId(fallbackId);
      setProfileDirty(false);
      if (activeMedia) await refreshManifest(activeMedia.id, fallbackId);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete profile");
    } finally {
      setBusy(null);
    }
  };

  const handleResetProfile = async (policyId: string) => {
    setError(null);
    setBusy("Resetting preset…");
    try {
      const reset = await api.resetPolicy(policyId);
      setPolicies((prev) => prev.map((p) => (p.id === reset.id ? reset : p)));
      setProfileDirty(false);
      if (activeMedia) await refreshManifest(activeMedia.id, reset.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reset preset");
    } finally {
      setBusy(null);
    }
  };

  const handleSelectPolicy = async (policyId: string) => {
    setActivePolicyId(policyId);
    setProfileDirty(false);
    if (activeMedia) await refreshManifest(activeMedia.id, policyId);
  };

  const handleReviewEvent = async (ev: EventRecord, status: ReviewStatus) => {
    if (!activeMedia) return;
    try {
      const updated = await api.updateEvent(ev.id, { review_status: status });
      setEvents((prev) => prev.map((x) => (x.id === updated.id ? updated : x)));
      await refreshManifest(activeMedia.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update event");
    }
  };

  const handleTimeUpdate = useCallback(
    (t: number) => {
      setCurrentTimeS(t);
      if (activeMedia && t > 1) {
        setResumeMap((prev) => {
          if (Math.abs((prev[activeMedia.id] ?? 0) - t) < 2.0) return prev;
          const next = { ...prev, [activeMedia.id]: Math.round(t) };
          try {
            localStorage.setItem("veil_resume_map", JSON.stringify(next));
          } catch {
            // ignore quota errors
          }
          return next;
        });
      }
    },
    [activeMedia],
  );

  const handleBatchReviewEvents = async (eventIds: string[], status: ReviewStatus) => {
    if (!activeMedia || eventIds.length === 0) return;
    try {
      await api.batchReviewEvents(eventIds, status);
      const fresh = await api.listEvents(activeMedia.id);
      setEvents(fresh);
      await refreshManifest(activeMedia.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Batch review failed");
    }
  };

  const handleBatchAnalyzeUnscanned = async (items: MediaItem[]) => {
    setError(null);
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      setBusy(`Batch scanning ${i + 1}/${items.length}: ${item.filename}…`);
      try {
        const res = await api.analyzeMedia(item.id, {
          detector_ids: analysisSettings.detectorIds,
          analysis_mode: analysisSettings.analysisMode,
          sample_fps: analysisSettings.sampleFps,
          min_confidence: analysisSettings.minConfidence,
          max_gap_s: analysisSettings.maxGapS,
          pad_s: analysisSettings.padS,
          region_margin_pct: analysisSettings.regionMarginPct,
          respect_scene_boundaries: analysisSettings.respectSceneBoundaries,
          force_rerun: false,
        });
        setCoverageMap((prev) => ({ ...prev, [item.id]: res.coverage }));
        if (activeMedia?.id === item.id) {
          setEvents(res.events);
          await refreshManifest(item.id);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : `Failed scanning ${item.filename}`);
        break;
      }
    }
    setBusy(null);
  };

  const handleDeleteEvent = async (ev: EventRecord) => {
    if (!activeMedia) return;
    try {
      await api.deleteEvent(ev.id);
      setEvents((prev) => prev.filter((x) => x.id !== ev.id));
      if (selectedEventId === ev.id) setSelectedEventId(null);
      await refreshManifest(activeMedia.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete event");
    }
  };

  const handleDeleteMediaItems = async (ids: string[]) => {
    if (ids.length === 0) return;
    setError(null);
    try {
      await api.batchDeleteMedia(ids);
      const idSet = new Set(ids);
      setMediaList((prev) => prev.filter((m) => !idSet.has(m.id)));
      if (activeMedia && idSet.has(activeMedia.id)) {
        setActiveMedia(null);
        setEvents([]);
        setManifest(null);
        setSelectedEventId(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to remove media items");
    }
  };

  const handleClearAllLibrary = async () => {
    setError(null);
    try {
      await api.clearAllMedia();
      setMediaList([]);
      setActiveMedia(null);
      setEvents([]);
      setManifest(null);
      setSelectedEventId(null);
      setCoverageMap({});
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clear library");
    }
  };

  const handlePruneMissing = async () => {
    setError(null);
    try {
      const res = await api.pruneMissingMedia();
      if (res.pruned_ids.length > 0) {
        const idSet = new Set(res.pruned_ids);
        setMediaList((prev) => prev.filter((m) => !idSet.has(m.id)));
        if (activeMedia && idSet.has(activeMedia.id)) {
          setActiveMedia(null);
          setEvents([]);
          setManifest(null);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to prune missing files");
    }
  };

  const handleResetResume = (mediaId?: string) => {
    setResumeMap((prev) => {
      const next = mediaId ? { ...prev } : {};
      if (mediaId) delete next[mediaId];
      try {
        localStorage.setItem("veil_resume_map", JSON.stringify(next));
      } catch {
        // ignore
      }
      return next;
    });
  };

  const handleRescanItem = async (item: MediaItem) => {
    setError(null);
    const jid = crypto.randomUUID();
    setActiveJobId(jid);
    setBusy(`Re-scanning ${item.filename}…`);
    try {
      const res = await api.analyzeMedia(item.id, {
        detector_ids: analysisSettings.detectorIds,
        analysis_mode: analysisSettings.analysisMode,
        sample_fps: analysisSettings.sampleFps,
        min_confidence: analysisSettings.minConfidence,
        max_gap_s: analysisSettings.maxGapS,
        pad_s: analysisSettings.padS,
        region_margin_pct: analysisSettings.regionMarginPct,
        respect_scene_boundaries: analysisSettings.respectSceneBoundaries,
        force_rerun: true,
        job_id: jid,
      });
      setCoverageMap((prev) => ({ ...prev, [item.id]: res.coverage }));
      if (activeMedia?.id === item.id) {
        setEvents(res.events);
        await refreshManifest(item.id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed re-scanning ${item.filename}`);
    } finally {
      setActiveJobId(null);
      setBusy(null);
    }
  };

  const handleEditEventInterval = async (ev: EventRecord, startS: number, endS: number) => {
    if (!activeMedia || endS <= startS) return;
    try {
      const updated = await api.updateEvent(ev.id, { start_s: startS, end_s: endS });
      setEvents((prev) => prev.map((x) => (x.id === updated.id ? updated : x)));
      await refreshManifest(activeMedia.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to edit interval");
    }
  };

  const handleExport = async () => {
    if (!activeMedia || !activePolicy) return;
    setError(null);
    const jid = crypto.randomUUID();
    setActiveJobId(jid);
    setBusy("Rendering non-destructive filtered copy…");
    try {
      const result = await api.exportMedia(activeMedia.id, activePolicy.id, jid);
      setExportResult(result);
      setManifest(result.manifest);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed");
    } finally {
      setActiveJobId(null);
      setBusy(null);
    }
  };

  const selectedEvent = events.find((e) => e.id === selectedEventId) ?? null;

  return (
    <div className="veil-frame">
      {/* Narrow left navigation rail */}
      <nav className="nav-rail" aria-label="Primary navigation">
        <button
          className="rail-emblem"
          onClick={() => setView("studio")}
          title="yaak."
        >
          <VeilEmblem size={36} />
        </button>

        <div className="rail-nav">
          <button
            className={`rail-btn ${view === "library" ? "active" : ""}`}
            onClick={() => setView("library")}
            title="Library (1)"
            aria-label="Library"
          >
            <Folder size={18} />
          </button>
          <button
            className={`rail-btn ${view === "watch" ? "active" : ""}`}
            onClick={() => setView("watch")}
            title="Watch (2)"
            aria-label="Watch"
          >
            <Play size={18} />
          </button>
          <button
            className={`rail-btn ${view === "studio" ? "active" : ""}`}
            onClick={() => setView("studio")}
            title="Studio (3)"
            aria-label="Studio"
          >
            <Clapperboard size={18} />
          </button>
          <button
            className={`rail-btn ${view === "profiles" ? "active" : ""}`}
            onClick={() => setView("profiles")}
            title="Profiles (4)"
            aria-label="Profiles"
          >
            <Users size={18} />
          </button>
          <button
            className={`rail-btn ${view === "settings" ? "active" : ""}`}
            onClick={() => setView("settings")}
            title="Settings (5)"
            aria-label="Settings"
          >
            <Settings size={18} />
          </button>
        </div>
      </nav>

      {/* Main application column */}
      <div className="veil-main">
        <header className="topbar" data-tauri-drag-region>
          <div className="topbar-left" data-tauri-drag-region>
            <span className="wordmark" data-tauri-drag-region>yaak.</span>
            <span className="topbar-divider" data-tauri-drag-region />
            <span className="view-label" data-tauri-drag-region>{VIEW_LABELS[view]}</span>
            {activeMedia && view === "studio" && (
              <span className="dim mono" data-tauri-drag-region style={{ fontSize: 11.5, marginLeft: 4 }}>
                {activeMedia.filename}
              </span>
            )}
          </div>

          <div className="topbar-right">
            <button onClick={() => setOpenMediaModal(true)}>
              <span className="row" style={{ gap: 7 }}>
                <FolderOpen size={14} /> Open Media…
              </span>
            </button>

            <span className="local-indicator" title="All media and inference stay on 127.0.0.1">
              <span className={`local-dot ${health ? "" : "offline"}`} />
              <span>{health ? "Local" : "Offline"}</span>
            </span>

            <span className="topbar-divider" />

            <button
              className="btn-lilac"
              disabled={!activeMedia}
              onClick={() => {
                setExportResult(null);
                setExportModalOpen(true);
              }}
            >
              <span className="row" style={{ gap: 7 }}>
                <Upload size={14} /> Export
              </span>
            </button>

            <WindowControls />
          </div>
        </header>

        {error && (
          <div className="banner-error">
            <span>{error}</span>
            <button className="btn-ghost" onClick={() => setError(null)} style={{ padding: "2px 6px" }}>
              <X size={14} />
            </button>
          </div>
        )}

        {busy && (
          <div className="banner-busy">
            <div className="row" style={{ gap: 12, flex: 1 }}>
              <span style={{ fontWeight: 500 }}>{jobProgress?.stage || busy}</span>
              {jobProgress && (
                <>
                  <div className="progress-track">
                    <div
                      className={`progress-fill ${jobProgress.indeterminate ? "indeterminate" : ""}`}
                      style={
                        jobProgress.indeterminate ? undefined : { width: `${jobProgress.progress_pct}%` }
                      }
                    />
                  </div>
                  <span className="mono muted" style={{ fontSize: 11.5 }}>
                    {!jobProgress.indeterminate && `${jobProgress.progress_pct.toFixed(0)}%`}
                    {jobProgress.total_duration_s && jobProgress.total_duration_s > 0
                      ? ` • ${(jobProgress.analyzed_duration_s ?? 0).toFixed(1)}s / ${jobProgress.total_duration_s.toFixed(1)}s`
                      : ""}
                    {jobProgress.processed_frames > 0
                      ? ` • ${jobProgress.processed_frames}${jobProgress.total_frames_est > 0 ? `/${jobProgress.total_frames_est}` : ""} f`
                      : ""}
                    {jobProgress.realtime_factor ? ` • ${jobProgress.realtime_factor}× RT` : ""}
                    {` • ${jobProgress.elapsed_s.toFixed(1)}s`}
                    {jobProgress.eta_s !== null ? ` • ETA ${jobProgress.eta_s.toFixed(0)}s` : ""}
                  </span>
                  {jobProgress.cache_status && (
                    <span className="preset-lock-pill" style={{ textTransform: "capitalize" }}>
                      {jobProgress.cache_status}
                    </span>
                  )}
                </>
              )}
            </div>
            {activeJobId && (
              <button className="btn-danger" onClick={handleCancelJob} style={{ padding: "3px 10px" }}>
                Cancel
              </button>
            )}
          </div>
        )}

        {/* Active View (or First-Run Local Setup wizard on fresh PCs) */}
        {needsFirstRunSetup ? (
          <DependencyManager
            onboarding
            onBackendReady={() => {
              setNeedsFirstRunSetup(false);
              setBootstrapNonce((n) => n + 1);
            }}
            onDismissOnboarding={() => {
              setNeedsFirstRunSetup(false);
              setBootstrapNonce((n) => n + 1);
            }}
          />
        ) : (
          <>
        {view === "library" && (
          <LibraryView
            mediaList={mediaList}
            activeMediaId={activeMedia?.id ?? null}
            coverageMap={coverageMap}
            resumeMap={resumeMap}
            busy={!!busy}
            onOpenMediaModal={() => setOpenMediaModal(true)}
            onSelectForStudio={async (item) => {
              await loadMediaContext(item, activePolicyId, appSettings.viewing_protection_mode);
              setView("studio");
            }}
            onSelectForWatch={async (item, resumeAt) => {
              await loadMediaContext(item, activePolicyId, appSettings.viewing_protection_mode);
              if (resumeAt && resumeAt > 0) {
                setCurrentTimeS(resumeAt);
                void triggerProtectionAt(item, resumeAt, activePolicyId);
              }
              setView("watch");
            }}
            onBatchAnalyzeUnscanned={handleBatchAnalyzeUnscanned}
            onRescanItem={handleRescanItem}
            onDeleteItems={handleDeleteMediaItems}
            onClearAllLibrary={handleClearAllLibrary}
            onPruneMissing={handlePruneMissing}
            onResetResume={handleResetResume}
          />
        )}

        {view === "watch" && (
          <WatchView
            media={activeMedia}
            currentTimeS={currentTimeS}
            events={events}
            manifest={manifest}
            coverage={activeCoverage}
            policies={policies}
            activePolicyId={activePolicyId}
            safePreview={safePreview}
            unscannedBehavior={unscannedBehavior}
            viewingProtectionMode={appSettings.viewing_protection_mode}
            screeningFirstFrame={screeningFirstFrame}
            protectedBuffering={protectedBuffering}
            firstFrameOps={firstFrameOps}
            subtitleCues={subtitleCues}
            onSelectPolicy={handleSelectPolicy}
            onToggleSafePreview={setSafePreview}
            onTimeUpdate={handleTimeUpdate}
            onSeekRequest={(t) => {
              if (activeMedia) void triggerProtectionAt(activeMedia, t, activePolicyId);
            }}
            onJumpPrevEvent={() => jumpToAdjacentEvent(-1)}
            onJumpNextEvent={() => jumpToAdjacentEvent(1)}
            onOpenMediaModal={() => setOpenMediaModal(true)}
          />
        )}

        {view === "studio" && (
          <div className="studio-grid">
            <div className="studio-center">
              {activeMedia ? (
                <>
                  <CinemaViewport
                    media={activeMedia}
                    currentTimeS={currentTimeS}
                    events={events}
                    manifest={manifest}
                    coverage={activeCoverage}
                    safePreview={safePreview}
                    unscannedBehavior={unscannedBehavior}
                    viewingProtectionMode={appSettings.viewing_protection_mode}
                    screeningFirstFrame={screeningFirstFrame}
                    protectedBuffering={protectedBuffering}
                    firstFrameOps={firstFrameOps}
                    subtitleCues={subtitleCues}
                    onToggleSafePreview={setSafePreview}
                    onTimeUpdate={setCurrentTimeS}
                    onSeekRequest={(t) => {
                      if (activeMedia) void triggerProtectionAt(activeMedia, t, activePolicyId);
                    }}
                    onJumpPrevEvent={() => jumpToAdjacentEvent(-1)}
                    onJumpNextEvent={() => jumpToAdjacentEvent(1)}
                  />
                  <MultitrackTimeline
                    mediaId={activeMedia.id}
                    durationS={activeMedia.duration_s}
                    currentTimeS={currentTimeS}
                    hasAudio={activeMedia.has_audio}
                    waveformPeaks={waveformPeaks}
                    events={events}
                    sceneBoundaries={activeMedia.scene_boundaries}
                    manifest={manifest}
                    coverage={activeCoverage}
                    selectedEventId={selectedEventId}
                    useCachedAnalysis={appSettings.use_cached_analysis}
                    viewingProtectionMode={appSettings.viewing_protection_mode}
                    busy={!!busy}
                    onToggleUseCache={(next) => void handleChangeAppSettings({ use_cached_analysis: next })}
                    onSeek={(t) => {
                      setCurrentTimeS(t);
                      void triggerProtectionAt(activeMedia, t, activePolicyId);
                    }}
                    onSelectEvent={(ev) => {
                      setSelectedEventId(ev.id);
                      setCurrentTimeS(Number(((ev.start_s + ev.end_s) / 2).toFixed(3)));
                    }}
                    onReviewEvent={handleReviewEvent}
                    onDeleteEvent={handleDeleteEvent}
                    onAnalyze={handleAnalyze}
                  />
                </>
              ) : (
                <div className="watch-stage">
                  <div className="surface-block" style={{ maxWidth: 440, textAlign: "center", padding: 36 }}>
                    <EmptyCinemaArt />
                    <h2 className="serif" style={{ fontSize: 24, margin: "0 0 8px" }}>
                      Open media to begin
                    </h2>
                    <p className="muted" style={{ margin: "0 0 18px" }}>
                      Load a local video file to inspect detections on the multitrack timeline and
                      configure viewing rules.
                    </p>
                    <button className="btn-lilac" onClick={() => setOpenMediaModal(true)}>
                      Open Media…
                    </button>
                  </div>
                </div>
              )}
            </div>

            <StudioInspector
              policies={policies}
              policy={activePolicy}
              selectedEvent={selectedEvent}
              events={events}
              mediaFps={activeMedia?.fps ?? 30}
              mediaDuration={activeMedia?.duration_s ?? 0}
              width={sidebarWidth}
              collapsed={sidebarCollapsed}
              onResizeWidth={handleResizeSidebar}
              onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
              onSelectPolicy={handleSelectPolicy}
              onQuickRuleChange={handleQuickRuleChange}
              onSelectEvent={(ev) => {
                setSelectedEventId(ev.id);
                setCurrentTimeS(Number(((ev.start_s + ev.end_s) / 2).toFixed(3)));
              }}
              onReviewEvent={handleReviewEvent}
              onDeleteEvent={handleDeleteEvent}
              onBatchReviewEvents={handleBatchReviewEvents}
              onEditEventInterval={handleEditEventInterval}
              onClearSelection={() => setSelectedEventId(null)}
            />
          </div>
        )}

        {view === "profiles" && (
          <ProfilesView
            policies={policies}
            activePolicy={activePolicy}
            hasUnsavedChanges={profileDirty}
            saving={!!busy}
            onSelectPolicy={handleSelectPolicy}
            onChangeRule={handleProfileRuleChange}
            onToggleConservativeScene={(enabled) => {
              if (!activePolicy) return;
              setPolicies((prev) =>
                prev.map((p) => (p.id === activePolicy.id ? { ...p, conservative_scene_protection: enabled } : p)),
              );
              setProfileDirty(true);
            }}
            onSavePolicy={handleSaveProfile}
            onCreateProfile={handleCreateProfile}
            onDuplicateProfile={handleDuplicateProfile}
            onRenameProfile={handleRenameProfile}
            onDeleteProfile={handleDeleteProfile}
            onResetProfile={handleResetProfile}
          />
        )}

        {view === "settings" && (
          <SettingsView
            detectors={detectors}
            settings={analysisSettings}
            appSettings={appSettings}
            health={health}
            unscannedBehavior={unscannedBehavior}
            onChangeUnscannedBehavior={handleChangeUnscannedBehavior}
            onChangeAppSettings={(patch) => void handleChangeAppSettings(patch)}
            onChangeSettings={(patch) =>
              setAnalysisSettings((prev) => ({ ...prev, ...patch }))
            }
            onAnalysisCacheCleared={() => {
              if (activeMedia) {
                void loadMediaContext(activeMedia, activePolicyId, "unfiltered");
              }
            }}
            onBackendReady={() => setBootstrapNonce((n) => n + 1)}
          />
        )}
          </>
        )}
      </div>

      {/* Open Media Modal */}
      {openMediaModal && (
        <div className="modal-backdrop" onClick={() => setOpenMediaModal(false)}>
          <form
            className="modal-panel"
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleIngest}
          >
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h2 className="serif" style={{ fontSize: 22, margin: 0 }}>
                Open Local Media
              </h2>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => setOpenMediaModal(false)}
                style={{ padding: 4 }}
              >
                <X size={16} />
              </button>
            </div>

            <label className="field-label">
              <span>Local video path</span>
              <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
                <input
                  type="text"
                  autoFocus
                  placeholder="D:\Videos\clip.mp4"
                  value={filePathInput}
                  onChange={(e) => setFilePathInput(e.target.value)}
                  style={{ flex: 1, minWidth: 0 }}
                />
                <button
                  type="button"
                  disabled={pickingKind !== null || !!busy}
                  onClick={() => handleBrowse("video")}
                >
                  {pickingKind === "video" ? "Opening…" : "Browse…"}
                </button>
              </div>
            </label>

            <label className="field-label">
              <span>Subtitle file (optional — .srt, .vtt, .ass)</span>
              <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
                <input
                  type="text"
                  placeholder="Auto-detected if matching filename exists"
                  value={subtitlePathInput}
                  onChange={(e) => setSubtitlePathInput(e.target.value)}
                  style={{ flex: 1, minWidth: 0 }}
                />
                <button
                  type="button"
                  disabled={pickingKind !== null || !!busy}
                  onClick={() => handleBrowse("subtitle")}
                >
                  {pickingKind === "subtitle" ? "Opening…" : "Browse…"}
                </button>
              </div>
            </label>

            <p className="dim" style={{ margin: 0, fontSize: 11.5 }}>
              Original media is never modified or uploaded. Analysis results are cached locally by
              file fingerprint.
            </p>

            <div className="row" style={{ justifyContent: "flex-end" }}>
              <button type="button" onClick={() => setOpenMediaModal(false)}>
                Cancel
              </button>
              <button
                type="submit"
                className="btn-lilac"
                disabled={!filePathInput.trim() || !!busy}
              >
                Import & Probe
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Export Modal */}
      {exportModalOpen && activeMedia && (
        <div className="modal-backdrop" onClick={() => setExportModalOpen(false)}>
          <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h2 className="serif" style={{ fontSize: 22, margin: 0 }}>
                Export Filtered Copy
              </h2>
              <button
                className="btn-ghost"
                onClick={() => setExportModalOpen(false)}
                style={{ padding: 4 }}
              >
                <X size={16} />
              </button>
            </div>

            {manifest && (
              <div className="surface-block stack mono" style={{ gap: 5, fontSize: 12 }}>
                <div>Profile: {manifest.policy_name}</div>
                <div>Visual masks: {manifest.visual_ops.length}</div>
                <div>Audio edits: {manifest.audio_ops.length}</div>
                <div>Subtitle redactions: {manifest.subtitle_ops.length}</div>
                <div>Skipped intervals: {manifest.skip_intervals.length}</div>
                <div>
                  Output duration: {manifest.expected_output_duration_s.toFixed(2)}s (from{" "}
                  {manifest.source_duration_s.toFixed(2)}s)
                </div>
                {manifest.unanalyzed_intervals.length > 0 && (
                  <div style={{ color: "var(--lilac-bright)", marginTop: 4 }}>
                    Note: {manifest.unanalyzed_intervals.length} unanalyzed interval(s) remain
                    unverified.
                  </div>
                )}
              </div>
            )}

            {exportResult && (
              <div
                className="surface-block stack mono"
                style={{
                  gap: 4,
                  fontSize: 11.5,
                  borderColor: "var(--lilac-border)",
                }}
              >
                <strong style={{ color: "var(--lilac-bright)" }}>
                  Export Complete ({exportResult.render_mode})
                </strong>
                <div>Video: {exportResult.output_video_path}</div>
                {exportResult.output_subtitle_path && (
                  <div>Subtitles: {exportResult.output_subtitle_path}</div>
                )}
                <div>
                  Duration: {exportResult.actual_video_duration_s}s • A/V Drift:{" "}
                  {exportResult.av_sync_drift_ms ?? 0} ms • Render: {exportResult.render_time_s}s
                </div>
              </div>
            )}

            <div className="row" style={{ justifyContent: "flex-end" }}>
              <button onClick={() => setExportModalOpen(false)}>Close</button>
              <button className="btn-lilac" disabled={!!busy} onClick={handleExport}>
                {busy ? "Exporting…" : "Render Filtered Copy"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
