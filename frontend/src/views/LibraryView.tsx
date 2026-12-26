import React, { useMemo, useState } from "react";
import {
  CheckSquare,
  Clapperboard,
  Film,
  FolderPlus,
  History,
  Play,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Square,
  Trash2,
  Unlink,
} from "lucide-react";
import { api } from "../api";
import { ContextMenu, type ContextMenuItem } from "../components/ContextMenu";
import { EmptyLibraryArt } from "../components/YaakIllustrations";
import type { CoverageReport, MediaItem } from "../types";
import { formatBytes, formatShortTime } from "../utils/format";

interface LibraryViewProps {
  mediaList: MediaItem[];
  activeMediaId: string | null;
  coverageMap: Record<string, CoverageReport>;
  resumeMap: Record<string, number>;
  busy: boolean;
  onOpenMediaModal: () => void;
  onSelectForStudio: (item: MediaItem) => void;
  onSelectForWatch: (item: MediaItem, resumeAt?: number) => void;
  onBatchAnalyzeUnscanned: (items: MediaItem[]) => void;
  onRescanItem: (item: MediaItem) => void;
  onDeleteItems: (ids: string[]) => void;
  onClearAllLibrary: () => void;
  onPruneMissing: () => void;
  onResetResume: (mediaId?: string) => void;
}

export const LibraryView: React.FC<LibraryViewProps> = ({
  mediaList,
  activeMediaId,
  coverageMap,
  resumeMap,
  busy,
  onOpenMediaModal,
  onSelectForStudio,
  onSelectForWatch,
  onBatchAnalyzeUnscanned,
  onRescanItem,
  onDeleteItems,
  onClearAllLibrary,
  onPruneMissing,
  onResetResume,
}) => {
  const [query, setQuery] = useState("");
  const [filterStatus, setFilterStatus] = useState<"all" | "scanned" | "unscanned">("all");
  const [sortBy, setSortBy] = useState<"recent" | "name" | "duration">("recent");
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [brokenThumbs, setBrokenThumbs] = useState<Set<string>>(new Set());
  const [confirmClear, setConfirmClear] = useState(false);
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number; item: MediaItem } | null>(null);

  const unscannedItems = useMemo(
    () => mediaList.filter((m) => !(coverageMap[m.id]?.fully_analyzed ?? false)),
    [mediaList, coverageMap],
  );

  const hasResumeHistory = useMemo(
    () => Object.values(resumeMap).some((v) => v > 2),
    [resumeMap],
  );

  const visibleMedia = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = mediaList.filter((m) => {
      if (q && !m.filename.toLowerCase().includes(q) && !m.file_path.toLowerCase().includes(q)) {
        return false;
      }
      const scanned = coverageMap[m.id]?.fully_analyzed ?? false;
      if (filterStatus === "scanned" && !scanned) return false;
      if (filterStatus === "unscanned" && scanned) return false;
      return true;
    });
    return [...filtered].sort((a, b) => {
      if (sortBy === "name") return a.filename.localeCompare(b.filename);
      if (sortBy === "duration") return b.duration_s - a.duration_s;
      return b.created_at.localeCompare(a.created_at);
    });
  }, [mediaList, query, filterStatus, sortBy, coverageMap]);

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const allVisibleSelected =
    visibleMedia.length > 0 && visibleMedia.every((m) => selectedIds.has(m.id));

  const toggleSelectAll = () => {
    if (allVisibleSelected) {
      setSelectedIds(new Set());
    } else {
      setSelectedIds(new Set(visibleMedia.map((m) => m.id)));
    }
  };

  const handleDeleteSelected = () => {
    if (selectedIds.size === 0) return;
    onDeleteItems(Array.from(selectedIds));
    setSelectedIds(new Set());
  };

  const buildCardContextItems = (item: MediaItem): ContextMenuItem[] => {
    const resumeAt = resumeMap[item.id] ?? 0;
    return [
      {
        id: "studio",
        label: "Open in Studio",
        icon: <Clapperboard size={13} />,
        onSelect: () => onSelectForStudio(item),
      },
      {
        id: "watch",
        label: resumeAt > 2 ? `Watch (Resume ${formatShortTime(resumeAt)})` : "Watch Filtered",
        icon: <Play size={13} />,
        onSelect: () => onSelectForWatch(item, resumeAt > 2 ? resumeAt : 0),
      },
      {
        id: "rescan",
        label: "Re-scan Clip",
        icon: <RefreshCw size={13} />,
        disabled: busy,
        dividerBefore: true,
        onSelect: () => onRescanItem(item),
      },
      {
        id: "reset-resume",
        label: "Reset Resume Position",
        icon: <RotateCcw size={13} />,
        disabled: resumeAt <= 2,
        onSelect: () => onResetResume(item.id),
      },
      {
        id: "select",
        label: selectedIds.has(item.id) ? "Deselect Item" : "Select Item",
        icon: selectedIds.has(item.id) ? <CheckSquare size={13} /> : <Square size={13} />,
        onSelect: () => toggleSelect(item.id),
      },
      {
        id: "remove",
        label: "Remove from Library",
        icon: <Trash2 size={13} />,
        danger: true,
        dividerBefore: true,
        onSelect: () => {
          onDeleteItems([item.id]);
          setSelectedIds((prev) => {
            const next = new Set(prev);
            next.delete(item.id);
            return next;
          });
        },
      },
    ];
  };

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h1 className="page-title">Library</h1>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Local media catalog ({mediaList.length} item{mediaList.length === 1 ? "" : "s"}).
              Right-click any item for quick actions; original files are never modified.
            </p>
          </div>
          <div className="row" style={{ flexWrap: "wrap", gap: 8 }}>
            {unscannedItems.length > 0 && (
              <button
                disabled={busy}
                onClick={() => onBatchAnalyzeUnscanned(unscannedItems)}
                title="Analyze all unscanned items sequentially using current Settings"
              >
                <span className="row" style={{ gap: 6 }}>
                  <Sparkles size={13} /> Scan {unscannedItems.length} Unscanned
                </span>
              </button>
            )}
            <button className="btn-lilac" onClick={onOpenMediaModal}>
              <span className="row" style={{ gap: 7 }}>
                <FolderPlus size={14} /> Open Media…
              </span>
            </button>
          </div>
        </div>

        {mediaList.length > 0 && (
          <div className="library-toolbar">
            <div className="row" style={{ flex: 1, minWidth: 220, maxWidth: 360, position: "relative" }}>
              <Search
                size={14}
                style={{ position: "absolute", left: 10, color: "var(--text-dim)", pointerEvents: "none" }}
              />
              <input
                type="text"
                placeholder="Search local media…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                style={{ width: "100%", paddingLeft: 32 }}
              />
            </div>

            <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
              <div className="segmented" role="group" aria-label="Filter by scan state">
                {(["all", "scanned", "unscanned"] as const).map((f) => (
                  <button
                    key={f}
                    className={filterStatus === f ? "active" : ""}
                    onClick={() => setFilterStatus(f)}
                    style={{ textTransform: "capitalize" }}
                  >
                    {f}
                  </button>
                ))}
              </div>

              <select
                value={sortBy}
                onChange={(e) => setSortBy(e.target.value as "recent" | "name" | "duration")}
                aria-label="Sort media"
              >
                <option value="recent">Sort: Recent</option>
                <option value="name">Sort: Name</option>
                <option value="duration">Sort: Duration</option>
              </select>

              <button
                type="button"
                onClick={toggleSelectAll}
                title={allVisibleSelected ? "Deselect all visible" : "Select all visible"}
                style={{ fontSize: 12, padding: "5px 9px" }}
              >
                <span className="row" style={{ gap: 5 }}>
                  {allVisibleSelected ? <CheckSquare size={13} /> : <Square size={13} />}
                  {selectedIds.size > 0 ? `${selectedIds.size} selected` : "Select"}
                </span>
              </button>

              {selectedIds.size > 0 && (
                <button
                  type="button"
                  className="btn-danger"
                  onClick={handleDeleteSelected}
                  disabled={busy}
                  style={{ fontSize: 12, padding: "5px 9px" }}
                >
                  <span className="row" style={{ gap: 5 }}>
                    <Trash2 size={13} /> Remove ({selectedIds.size})
                  </span>
                </button>
              )}

              {hasResumeHistory && (
                <button
                  type="button"
                  onClick={() => onResetResume()}
                  title="Clear all saved watch resume positions"
                  style={{ fontSize: 12, padding: "5px 9px" }}
                >
                  <span className="row" style={{ gap: 5 }}>
                    <History size={13} /> Clear History
                  </span>
                </button>
              )}

              <button
                type="button"
                onClick={onPruneMissing}
                disabled={busy}
                title="Remove library entries whose source files were moved or deleted from disk"
                style={{ fontSize: 12, padding: "5px 9px" }}
              >
                <span className="row" style={{ gap: 5 }}>
                  <Unlink size={13} /> Prune Missing
                </span>
              </button>

              {!confirmClear ? (
                <button
                  type="button"
                  className="btn-danger"
                  disabled={busy}
                  onClick={() => setConfirmClear(true)}
                  title="Remove all entries from the Yaak library (original video files are never deleted)"
                  style={{ fontSize: 12, padding: "5px 9px" }}
                >
                  <span className="row" style={{ gap: 5 }}>
                    <Trash2 size={13} /> Clear Library
                  </span>
                </button>
              ) : (
                <div className="row" style={{ gap: 4 }}>
                  <button
                    type="button"
                    className="btn-danger"
                    style={{ fontSize: 12, padding: "5px 9px", background: "rgba(217,107,120,0.18)" }}
                    onClick={() => {
                      setConfirmClear(false);
                      setSelectedIds(new Set());
                      onClearAllLibrary();
                    }}
                  >
                    Confirm Clear All?
                  </button>
                  <button
                    type="button"
                    className="btn-ghost"
                    style={{ fontSize: 12, padding: "5px 7px" }}
                    onClick={() => setConfirmClear(false)}
                  >
                    Cancel
                  </button>
                </div>
              )}
            </div>
          </div>
        )}

        {mediaList.length === 0 ? (
          <div className="surface-block" style={{ padding: "54px 24px", textAlign: "center" }}>
            <EmptyLibraryArt />
            <h3 className="serif" style={{ fontSize: 22, margin: "0 0 8px" }}>
              Your local library is empty
            </h3>
            <p className="muted" style={{ margin: "0 0 18px" }}>
              Import a local video file (MP4, MKV, 10-bit HEVC) to scan locally, review events, and
              watch with live or strict pre-rendered filtering.
            </p>
            <button className="btn-lilac" onClick={onOpenMediaModal}>
              Open Media…
            </button>
          </div>
        ) : visibleMedia.length === 0 ? (
          <div className="surface-block" style={{ padding: "36px 24px", textAlign: "center" }}>
            <p className="muted" style={{ margin: 0 }}>
              No media matches your current search or filter.
            </p>
          </div>
        ) : (
          <div className="library-grid">
            {visibleMedia.map((item) => {
              const cov = coverageMap[item.id];
              const isAnalyzed = cov?.fully_analyzed ?? false;
              const resumeAt = resumeMap[item.id] ?? 0;
              const isSelected = selectedIds.has(item.id);
              const thumbBroken = brokenThumbs.has(item.id);

              return (
                <div
                  key={item.id}
                  className={`media-card ${activeMediaId === item.id ? "active" : ""} ${isSelected ? "selected" : ""}`}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    setCtxMenu({ x: e.clientX, y: e.clientY, item });
                  }}
                >
                  <div className="media-thumb">
                    {!thumbBroken ? (
                      <img
                        src={api.previewUrl(item.id, Math.min(1.0, item.duration_s * 0.25), true)}
                        alt={item.filename}
                        loading="lazy"
                        onError={() =>
                          setBrokenThumbs((prev) => {
                            const next = new Set(prev);
                            next.add(item.id);
                            return next;
                          })
                        }
                      />
                    ) : (
                      <div className="media-thumb-fallback">
                        <Film size={24} style={{ opacity: 0.45 }} />
                        <span>Source file missing</span>
                      </div>
                    )}

                    <button
                      type="button"
                      className={`media-select-btn ${isSelected ? "checked" : ""}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        toggleSelect(item.id);
                      }}
                      title={isSelected ? "Deselect item" : "Select item"}
                      aria-label={`Select ${item.filename}`}
                    >
                      {isSelected ? <CheckSquare size={14} /> : <Square size={14} />}
                    </button>

                    <span
                      className="mono"
                      style={{
                        position: "absolute",
                        right: 8,
                        bottom: 8,
                        background: "rgba(10, 8, 13, 0.84)",
                        padding: "2px 6px",
                        borderRadius: 4,
                        fontSize: 11,
                      }}
                    >
                      {formatShortTime(item.duration_s)}
                    </span>
                    {resumeAt > 2 && resumeAt < item.duration_s - 3 && (
                      <div
                        style={{
                          position: "absolute",
                          left: 0,
                          right: 0,
                          bottom: 0,
                          height: 3,
                          background: "rgba(255,255,255,0.12)",
                        }}
                      >
                        <div
                          style={{
                            width: `${Math.min(100, (resumeAt / Math.max(1, item.duration_s)) * 100)}%`,
                            height: "100%",
                            background: "var(--lilac)",
                          }}
                        />
                      </div>
                    )}
                  </div>

                  <div className="media-card-body">
                    <div
                      style={{
                        fontWeight: 500,
                        whiteSpace: "nowrap",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                      }}
                      title={item.file_path}
                    >
                      {item.filename}
                    </div>

                    <div className="row muted mono" style={{ fontSize: 11, gap: 6, flexWrap: "nowrap", overflow: "hidden" }}>
                      <span>
                        {item.width}×{item.height}
                      </span>
                      <span>•</span>
                      <span>{formatBytes(item.file_size_bytes)}</span>
                      {(item.subtitle_path || item.embedded_subtitle_count > 0) && (
                        <>
                          <span>•</span>
                          <span>
                            {item.subtitle_path
                              ? "Subs"
                              : `${item.embedded_subtitle_count} subs`}
                          </span>
                        </>
                      )}
                    </div>

                    <div className="status-dot-label" title={cov?.coverage_summary ?? "Not yet scanned"}>
                      <span className={isAnalyzed ? "dot-ready" : "dot-pending"} />
                      <span style={{ fontSize: 11 }}>
                        {cov?.coverage_summary ?? "Not yet scanned — unverified"}
                      </span>
                    </div>

                    <div className="row" style={{ gap: 8, marginTop: 4 }}>
                      <button
                        className="btn-lilac"
                        style={{ flex: 1, whiteSpace: "nowrap", padding: "6px 8px" }}
                        onClick={() => onSelectForStudio(item)}
                      >
                        <span className="row" style={{ justifyContent: "center", gap: 5 }}>
                          <Clapperboard size={13} /> Studio
                        </span>
                      </button>
                      <button
                        style={{ flex: 1, whiteSpace: "nowrap", padding: "6px 8px" }}
                        onClick={() => onSelectForWatch(item, resumeAt > 2 ? resumeAt : 0)}
                      >
                        <span className="row" style={{ justifyContent: "center", gap: 5 }}>
                          <Play size={13} />
                          {resumeAt > 2 && resumeAt < item.duration_s - 3
                            ? formatShortTime(resumeAt)
                            : "Watch"}
                        </span>
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {ctxMenu && (
        <ContextMenu
          x={ctxMenu.x}
          y={ctxMenu.y}
          items={buildCardContextItems(ctxMenu.item)}
          onClose={() => setCtxMenu(null)}
        />
      )}
    </div>
  );
};
