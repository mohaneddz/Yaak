import React, { useEffect, useState } from "react";
import { Copy, Minus, Square, X } from "lucide-react";

function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export const WindowControls: React.FC = () => {
  const [maximized, setMaximized] = useState(false);
  const inTauri = isTauriRuntime();

  useEffect(() => {
    if (!inTauri) return;
    let unlisten: (() => void) | undefined;
    let mounted = true;

    import("@tauri-apps/api/window").then(async ({ getCurrentWindow }) => {
      const win = getCurrentWindow();
      const update = async () => {
        try {
          const isMax = await win.isMaximized();
          if (mounted) setMaximized(isMax);
        } catch {
          // ignore
        }
      };
      await update();
      try {
        unlisten = await win.onResized(update);
      } catch {
        // ignore
      }
    });

    return () => {
      mounted = false;
      if (unlisten) unlisten();
    };
  }, [inTauri]);

  if (!inTauri) return null;

  const handleMinimize = async () => {
    const { getCurrentWindow } = await import("@tauri-apps/api/window");
    await getCurrentWindow().minimize();
  };

  const handleToggleMaximize = async () => {
    const { getCurrentWindow } = await import("@tauri-apps/api/window");
    const win = getCurrentWindow();
    await win.toggleMaximize();
    setMaximized(await win.isMaximized());
  };

  const handleClose = async () => {
    const { getCurrentWindow } = await import("@tauri-apps/api/window");
    await getCurrentWindow().close();
  };

  return (
    <div className="window-controls" aria-label="Window controls">
      <button
        type="button"
        className="win-btn"
        onClick={handleMinimize}
        title="Minimize"
        aria-label="Minimize window"
      >
        <Minus size={14} />
      </button>
      <button
        type="button"
        className="win-btn"
        onClick={handleToggleMaximize}
        title={maximized ? "Restore" : "Maximize"}
        aria-label={maximized ? "Restore window" : "Maximize window"}
      >
        {maximized ? <Copy size={12} /> : <Square size={12} />}
      </button>
      <button
        type="button"
        className="win-btn win-btn-close"
        onClick={handleClose}
        title="Close"
        aria-label="Close window"
      >
        <X size={15} />
      </button>
    </div>
  );
};
