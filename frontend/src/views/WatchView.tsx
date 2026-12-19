import React from "react";
import { CinemaViewport } from "../components/CinemaViewport";
import type { CoverageReport, EditManifest, EventRecord, MediaItem, PolicyRecord } from "../types";

interface WatchViewProps {
  media: MediaItem | null;
  currentTimeS: number;
  events: EventRecord[];
  manifest: EditManifest | null;
  coverage: CoverageReport | null;
  policies: PolicyRecord[];
  activePolicyId: string;
  safePreview: boolean;
  onSelectPolicy: (policyId: string) => void;
  onToggleSafePreview: (next: boolean) => void;
  onTimeUpdate: (t: number) => void;
  onJumpPrevEvent: () => void;
  onJumpNextEvent: () => void;
  onOpenMediaModal: () => void;
}

export const WatchView: React.FC<WatchViewProps> = ({
  media,
  currentTimeS,
  events,
  manifest,
  coverage,
  policies,
  activePolicyId,
  safePreview,
  onSelectPolicy,
  onToggleSafePreview,
  onTimeUpdate,
  onJumpPrevEvent,
  onJumpNextEvent,
  onOpenMediaModal,
}) => {
  if (!media) {
    return (
      <div className="watch-stage">
        <div className="surface-block" style={{ maxWidth: 460, textAlign: "center", padding: 36 }}>
          <h2 className="serif" style={{ fontSize: 24, margin: "0 0 8px" }}>
            Nothing loaded for viewing
          </h2>
          <p className="muted" style={{ margin: "0 0 18px" }}>
            Open a local video or select one from your Library to watch with live profile filtering.
          </p>
          <button className="btn-lilac" onClick={onOpenMediaModal}>
            Open Media…
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="watch-stage">
      <div className="watch-player-wrap">
        <div className="row" style={{ justifyContent: "space-between", padding: "0 20px" }}>
          <div>
            <div className="serif" style={{ fontSize: 20 }}>
              {media.filename}
            </div>
            <div className="muted" style={{ fontSize: 12 }}>
              Live filtered playback — visual masks, audio muting, and interval skips follow the
              active profile.
            </div>
          </div>

          <div className="row">
            <span className="muted" style={{ fontSize: 12 }}>
              Profile
            </span>
            <select
              value={activePolicyId}
              onChange={(e) => onSelectPolicy(e.target.value)}
              aria-label="Viewing profile"
            >
              {policies.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        <CinemaViewport
          media={media}
          currentTimeS={currentTimeS}
          events={events}
          manifest={manifest}
          coverage={coverage}
          safePreview={safePreview}
          enforceSafeUnanalyzed={true}
          onToggleSafePreview={onToggleSafePreview}
          onTimeUpdate={onTimeUpdate}
          onJumpPrevEvent={onJumpPrevEvent}
          onJumpNextEvent={onJumpNextEvent}
        />
      </div>
    </div>
  );
};
