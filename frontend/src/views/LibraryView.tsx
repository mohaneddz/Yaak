import React, { useMemo, useState } from "react";
import { Clapperboard, FolderPlus, Play, Search, Sparkles } from "lucide-react";
import { api } from "../api";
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
}) => {
  const [query, setQuery] = useState("");
  const [filterStatus, setFilterStatus] = useState<"all" | "scanned" | "unscanned">("all");
  const [sortBy, setSortBy] = useState<"recent" | "name" | "duration">("recent");

  const unscannedItems = useMemo(
    () => mediaList.filter((m) => !(coverageMap[m.id]?.fully_analyzed ?? false)),
    [mediaList, coverageMap],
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

  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h1 className="page-title">Library</h1>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Local media catalog ({mediaList.length} item{mediaList.length === 1 ? "" : "s"}).
              Thumbnails stay blurred by default; original files are never modified.
            </p>
          </div>
          <div className="row">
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
          <div className="row" style={{ justifyContent: "space-between", gap: 12 }}>
            <div className="row" style={{ flex: 1, maxWidth: 380, position: "relative" }}>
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

            <div className="row" style={{ gap: 10 }}>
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
            </div>
          </div>
        )}

        {mediaList.length === 0 ? (
          <div className="surface-block" style={{ padding: "54px 24px", textAlign: "center" }}>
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

              return (
                <div
                  key={item.id}
                  className={`media-card ${activeMediaId === item.id ? "active" : ""}`}
                >
                  <div className="media-thumb">
                    <img
                      src={api.previewUrl(item.id, Math.min(1.0, item.duration_s * 0.25), true)}
                      alt={item.filename}
                      loading="lazy"
                    />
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

                    <div className="row muted mono" style={{ fontSize: 11, gap: 8 }}>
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
                              : `${item.embedded_subtitle_count} embedded subs`}
                          </span>
                        </>
                      )}
                    </div>

                    <div className="status-dot-label" title={cov?.coverage_summary ?? "Not yet scanned"}>
                      <span className={isAnalyzed ? "dot-sage" : "dot-amber"} />
                      <span style={{ fontSize: 11 }}>
                        {cov?.coverage_summary ?? "Not yet scanned — unverified"}
                      </span>
                    </div>

                    <div className="row" style={{ gap: 8, marginTop: 4 }}>
                      <button
                        className="btn-lilac"
                        style={{ flex: 1 }}
                        onClick={() => onSelectForStudio(item)}
                      >
                        <span className="row" style={{ justifyContent: "center", gap: 6 }}>
                          <Clapperboard size={13} /> Studio
                        </span>
                      </button>
                      <button
                        style={{ flex: 1 }}
                        onClick={() => onSelectForWatch(item, resumeAt > 2 ? resumeAt : 0)}
                      >
                        <span className="row" style={{ justifyContent: "center", gap: 6 }}>
                          <Play size={13} />{" "}
                          {resumeAt > 2 && resumeAt < item.duration_s - 3
                            ? `Resume ${formatShortTime(resumeAt)}`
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
    </div>
  );
};
