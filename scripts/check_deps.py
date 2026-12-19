from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from veil.diagnostics import collect_system_diagnostics


def main() -> None:
    diag = collect_system_diagnostics()
    diag["checks"].extend([
        {"name": "node", "ok": bool(shutil.which("node")), "detail": shutil.which("node") or "Not found"},
        {"name": "cargo", "ok": bool(shutil.which("cargo")), "detail": shutil.which("cargo") or "Optional (for Tauri desktop build)"},
    ])
    print(json.dumps(diag, indent=2))
    if not diag["all_required_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
