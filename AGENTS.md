# AGENTS.md — Engineering Guidelines for Veil

## Architectural Invariants

1. **Never hard-code censorship decisions inside detectors.**
   Detectors output timestamped events (`category`, `raw_label`, `start_s`, `end_s`, `confidence`, `source_model`, `tracked_regions`, `metadata`). Policies map categories to actions.
2. **Never modify original media files.**
   All filtering is represented as a non-destructive `EditManifest` and written to new output files in `exports/` (or a user-chosen destination).
3. **Loopback-only networking.**
   The FastAPI backend must bind exclusively to `127.0.0.1`. Never upload frames, media, or metadata to external services.
4. **Safe-by-default previews.**
   Thumbnails for flagged intervals must be blurred/obscured by default; revealing a preview must require an explicit user action in the UI.
5. **Honest capability reporting.**
   Clearly distinguish implemented, experimental, and planned categories. Distinguish synthetic pipeline tests from real detector-validation results.
6. **Cache analysis by source fingerprint, model version, and settings.**
   Changing a policy or reviewing events must never require re-running model inference.

## Development Workflow

### Backend (Python 3.11)
- Virtual environment: `backend\.venv\` (managed via `uv`).
- Run tests:
  ```powershell
  backend\.venv\Scripts\pytest.exe backend\tests
  ```
- Run dev server:
  ```powershell
  backend\.venv\Scripts\uvicorn.exe veil.main:app --app-dir backend --host 127.0.0.1 --port 8765 --reload
  ```

### Frontend (React + TypeScript + Vite)
- Install / build:
  ```powershell
  cd frontend
  npm install
  npm run build
  ```
- Run dev server:
  ```powershell
  cd frontend
  npm run dev
  ```

## Git Conventions
- Commit frequently and atomically using Conventional Commits (`feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`, `perf:`).
- Never commit generated video fixtures, SQLite databases, thumbnails, or exported videos.
