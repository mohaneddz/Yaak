import React from "react";
import { Eye, EyeOff, Shield } from "lucide-react";
import { api } from "../api";
import type { EventRecord, MediaItem } from "../types";

interface SafePreviewProps {
  media: MediaItem;
  currentTimeS: number;
  selectedEvent: EventRecord | null;
  safeMode: boolean;
  onToggleSafeMode: () => void;
  onStepTime: (deltaS: number) => void;
}

export const SafePreview: React.FC<SafePreviewProps> = ({
  media,
  currentTimeS,
  selectedEvent,
  safeMode,
  onToggleSafeMode,
  onStepTime,
}) => {
  const imgUrl = api.previewUrl(media.id, currentTimeS, safeMode, selectedEvent?.id);

  return (
    <div className="stack" style={{ gap: 10 }}>
      <div className="preview-box">
        <img src={imgUrl} alt={`Frame preview at ${currentTimeS.toFixed(2)}s`} />
        <div className="preview-banner">
          {safeMode ? (
            <span className="row" style={{ gap: 6 }}>
              <Shield size={13} /> Safe Preview Active (Blurred by default)
            </span>
          ) : (
            <span style={{ color: "var(--danger)" }}>
              Unblurred Preview Active — Sensitive frames visible
            </span>
          )}
        </div>
      </div>

      <div className="row" style={{ justifyContent: "space-between" }}>
        <div className="row">
          <button onClick={() => onStepTime(-1)}>-1.0s</button>
          <button onClick={() => onStepTime(-0.25)}>-0.25s</button>
          <button onClick={() => onStepTime(0.25)}>+0.25s</button>
          <button onClick={() => onStepTime(1)}>+1.0s</button>
        </div>

        <button
          className={safeMode ? "" : "danger"}
          onClick={onToggleSafeMode}
          title="Sensitive previews stay blurred by default until explicitly revealed"
        >
          <span className="row" style={{ gap: 6 }}>
            {safeMode ? <Eye size={14} /> : <EyeOff size={14} />}
            {safeMode ? "Reveal Frame" : "Re-enable Safe Blur"}
          </span>
        </button>
      </div>
    </div>
  );
};
