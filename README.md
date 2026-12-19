# Veil

Local-first, configurable AI media censorship and content-filtering desktop studio (`v0.4.0`).

```
Media -> Analysis -> Timestamped Events -> User Policy -> Strict or Live Playback / Export
```

## Quick Start (Windows)

```powershell
# 1. One-command setup (isolated Python 3.11 venv + frontend build + dependency check)
.\scripts\install.ps1              # add -WithAsr for Faster-Whisper, -BuildDesktop for Tauri 2 exe

# 2. Launch Veil (Web or Tauri 2 Desktop)
.\scripts\launch.ps1 -Mode web
.\scripts\launch.ps1 -Mode desktop
```

### Manual / Developer Commands
```powershell
# Dependency check
backend\.venv\Scripts\python.exe scripts\check_deps.py

# Backend (loopback-only 127.0.0.1:8765)
backend\.venv\Scripts\uvicorn.exe veil.main:app --app-dir backend --host 127.0.0.1 --port 8765 --reload

# Frontend (127.0.0.1:5173)
cd frontend && npm run dev

# Full regression test suite (12 tests)
backend\.venv\Scripts\pytest.exe -v backend\tests\
```

## Documentation
- [RELEASE.md](./RELEASE.md) — v0.4.0 release notes, installation, and honest limitations
- [PROJECT.md](./PROJECT.md) — Vision, principles, and capability matrix
- [ARCHITECTURE.md](./ARCHITECTURE.md) — Pipeline design and component boundaries
- [BENCHMARKS.md](./BENCHMARKS.md) — Phase-offset study, 1080p MKV/MP4 profiles, and export benchmarks
- [PROGRESS.md](./PROGRESS.md) — Completed milestones and unresolved limitations
- [ROADMAP.md](./ROADMAP.md) — Phased implementation plan
- [AGENTS.md](./AGENTS.md) — Engineering invariants and conventions
