from __future__ import annotations

import os
from pathlib import Path

# Project root is two levels above backend/veil/config.py
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

DATA_DIR = Path(os.environ.get("VEIL_DATA_DIR", PROJECT_ROOT / "data"))
DB_PATH = Path(os.environ.get("VEIL_DB_PATH", DATA_DIR / "veil.db"))
THUMBNAIL_DIR = DATA_DIR / "thumbnails"
FILTERED_CACHE_DIR = DATA_DIR / "filtered_cache"
EXPORT_DIR = Path(os.environ.get("VEIL_EXPORT_DIR", PROJECT_ROOT / "exports"))
FIXTURES_DIR = PROJECT_ROOT / "fixtures"

API_HOST = "127.0.0.1"
API_PORT = int(os.environ.get("VEIL_PORT", "8765"))

# Explicit pipeline component versions for deterministic cache invalidation
SCENE_DETECT_VERSION = "hist-mad-v2.0"
TRACKER_VERSION = "pose-conditioned-hierarchical-botsort-v3.1"
RENDERER_VERSION = "veil-canonical-render-v3.0"
POLICY_SCHEMA_VERSION = "decoupled-scene-v3.0"


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    THUMBNAIL_DIR.mkdir(parents=True, exist_ok=True)
    FILTERED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
