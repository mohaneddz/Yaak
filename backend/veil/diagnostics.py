from __future__ import annotations

import shutil
import subprocess
import sys
import onnxruntime as ort

from veil import __version__
from veil.config import DATA_DIR, EXPORT_DIR, FILTERED_CACHE_DIR
from veil.detectors.whisper_profanity import WhisperProfanityDetector


def _cmd_version(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5)
        if proc.returncode == 0:
            first = (proc.stdout or proc.stderr).splitlines()
            return first[0].strip() if first else "ok"
    except Exception:
        pass
    return None


def collect_system_diagnostics() -> dict:
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    ffmpeg_ver = _cmd_version(["ffmpeg", "-version"]) if ffmpeg_path else None
    ffprobe_ver = _cmd_version(["ffprobe", "-version"]) if ffprobe_path else None

    hwaccels: list[str] = []
    if ffmpeg_path:
        proc = subprocess.run(["ffmpeg", "-hide_banner", "-hwaccels"], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            hwaccels = [
                line.strip()
                for line in proc.stdout.splitlines()
                if line.strip() and "Hardware acceleration" not in line
            ]

    onnx_providers = ort.get_available_providers()
    whisper_ok = WhisperProfanityDetector.is_available()

    torch_cuda_ok = False
    torch_detail = "optional, not installed"
    try:
        import torch
        if torch.cuda.is_available():
            torch_cuda_ok = True
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            torch_detail = f"{torch.__version__} — {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)"
        else:
            torch_detail = f"{torch.__version__} (CPU only)"
    except ImportError:
        pass

    clip_ok = False
    try:
        import open_clip  # noqa: F401
        clip_ok = True
    except ImportError:
        pass

    checks = [
        {"name": "ffmpeg", "ok": bool(ffmpeg_path), "detail": ffmpeg_ver or "Not found in PATH"},
        {"name": "ffprobe", "ok": bool(ffprobe_path), "detail": ffprobe_ver or "Not found in PATH"},
        {"name": "onnxruntime", "ok": True, "detail": f"{ort.__version__} ({', '.join(onnx_providers)})"},
        {"name": "torch_cuda", "ok": torch_cuda_ok, "detail": torch_detail},
        {"name": "open_clip", "ok": clip_ok, "detail": "installed (Kissing/Intimacy/Context)" if clip_ok else "optional, not installed"},
        {"name": "faster_whisper", "ok": whisper_ok, "detail": "installed (lazy model download)" if whisper_ok else "optional, not installed"},
        {"name": "cuda_hwaccel", "ok": "cuda" in hwaccels, "detail": "NVDEC CUDA available" if "cuda" in hwaccels else "CPU decode fallback"},
    ]

    return {
        "version": __version__,
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "all_required_ok": bool(ffmpeg_path and ffprobe_path),
        "checks": checks,
        "paths": {
            "data_dir": str(DATA_DIR.resolve()),
            "filtered_cache_dir": str(FILTERED_CACHE_DIR.resolve()),
            "export_dir": str(EXPORT_DIR.resolve()),
        },
    }
