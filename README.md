# Veil

Local-first, configurable AI media censorship and content-filtering system.

```
Media -> Analysis -> Timestamped Events -> User Policy -> Playback or Export
```

## Quick Start (Development)

### 1. Backend (Python 3.11, Loopback-Only `127.0.0.1:8765`)
```powershell
backend\.venv\Scripts\uvicorn.exe veil.main:app --app-dir backend --host 127.0.0.1 --port 8765 --reload
```

### 2. Frontend (React + TypeScript + Vite on `127.0.0.1:5173`)
```powershell
cd frontend
npm run dev
```

### 3. Tests & Benchmarks
```powershell
backend\.venv\Scripts\pytest.exe -v backend\tests\test_pipeline.py
backend\.venv\Scripts\python.exe scripts\run_benchmarks.py
```

## Documentation
- [PROJECT.md](./PROJECT.md) — Vision, principles, and honest capability matrix
- [ARCHITECTURE.md](./ARCHITECTURE.md) — Pipeline design and component boundaries
- [ROADMAP.md](./ROADMAP.md) — Phased implementation plan
- [BENCHMARKS.md](./BENCHMARKS.md) — Real measured performance & A/V sync metrics
- [PROGRESS.md](./PROGRESS.md) — Current status and unresolved limitations
- [AGENTS.md](./AGENTS.md) — Engineering invariants and conventions
