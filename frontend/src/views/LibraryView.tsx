import React from "react";
import { Clapperboard, FolderPlus, Play } from "lucide-react";
import { api } from "../api";
import type { CoverageReport, MediaItem } from "../types";
import { formatBytes, formatShortTime } from "../utils/format";

interface LibraryViewProps {
  mediaList: MediaItem[];
  activeMediaId: string | null;
  coverageMap: Record<string, CoverageReport>;
  onOpenMediaModal: () => void;
  onSelectForStudio: (item: MediaItem) => void;
  onSelectForWatch: (item: MediaItem) => void;
}

export const LibraryView: React.FC<LibraryViewProps> = ({
  mediaList,
  activeMediaId,
  coverageMap,
  onOpenMediaModal,
  onSelectForStudio,
  onSelectForWatch,
}) => {
  return (
    <div className="page-scroll">
      <div className="page-container">
        <div className="page-header">
          <div>
            <h1 className="page-title">Library</h1>
            <p className="muted" style={{ margin: "4px 0 0" }}>
              Local media catalog. Thumbnails stay blurred by default; original files are never
              modified.
            </p>
          </div>
          <button className="btn-lilac" onClick={onOpenMediaModal}>
            <span className="row" style={{ gap: 7 }}>
              <FolderPlus size={14} /> Open Media…
            </span>
          </button>
        </div>

        {mediaList.length === 0 ? (
          <div className="surface-block" style={{ padding: "48px 24px", textAlign: "center" }}>
            <h3 className="serif" style={{ fontSize: 22, margin: "0 0 8px" }}>
              Your local library is empty
            </h3>
            <p className="muted" style={{ margin: "0 0 18px" }}>
              Import a local video file to probe metadata, analyze content, and build viewing rules.
            </p>
            <button className="btn-lilac" onClick={onOpenMediaModal}>
              Open Media…
            </button>
          </div>
        ) : (
          <div className="library-grid">
            {mediaList.map((item) => {
              const cov = coverageMap[item.id];
              const isAnalyzed = cov?.fully_analyzed ?? false;
              const ratio = cov ? Math.round(cov.analyzed_ratio * 100) : 0;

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

                    <div className="status-dot-label">
                      <span className={isAnalyzed ? "dot-sage" : "dot-amber"} />
                      <span>
                        {isAnalyzed
                          ? "Analyzed"
                          : ratio > 0
                            ? `Partial (${ratio}% analyzed)`
                            : "Unanalyzed — not verified safe"}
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
                      <button style={{ flex: 1 }} onClick={() => onSelectForWatch(item)}>
                        <span className="row" style={{ justifyContent: "center", gap: 6 }}>
                          <Play size={13} /> Watch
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
