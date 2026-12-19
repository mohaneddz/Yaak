from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

_TEXT_SUB_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
_BROWSER_VIDEO_CODECS = {"h264", "vp8", "vp9", "av1"}
_BROWSER_AUDIO_CODECS = {"aac", "mp3", "opus", "vorbis", "flac"}
_BROWSER_CONTAINERS = {".mp4", ".m4v", ".webm"}


@dataclass
class EmbeddedSubtitleStream:
    stream_index: int  # relative subtitle stream index (0:s:i)
    codec: str
    language: str | None = None
    title: str | None = None


@dataclass
class ProbeResult:
    file_path: str
    filename: str
    fingerprint: str
    file_size_bytes: int
    duration_s: float
    width: int
    height: int
    fps: float
    video_codec: str | None
    audio_codec: str | None
    has_audio: bool
    audio_sample_rate: int | None
    audio_channels: int | None
    audio_stream_count: int = 0
    pixel_format: str | None = None
    browser_compatible: bool = True
    embedded_subtitles: list[EmbeddedSubtitleStream] = field(default_factory=list)
    video_duration_s: float | None = None
    audio_duration_s: float | None = None


def compute_file_fingerprint(file_path: Path, chunk_size: int = 65536) -> str:
    """Fast, deterministic SHA-256 fingerprint based on size + head/mid/tail bytes (~2 ms)."""
    size = file_path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(str(size).encode("utf-8"))
    with file_path.open("rb") as f:
        if size <= chunk_size * 4:
            hasher.update(f.read())
        else:
            hasher.update(f.read(chunk_size))
            f.seek(size // 2)
            hasher.update(f.read(chunk_size))
            f.seek(max(0, size - chunk_size))
            hasher.update(f.read(chunk_size))
    return hasher.hexdigest()


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d != 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def probe_media(path: str | Path) -> ProbeResult:
    file_path = Path(path).resolve()
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Media file not found: {file_path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    s_streams = [s for s in streams if s.get("codec_type") == "subtitle"]
    a_stream = a_streams[0] if a_streams else None

    if v_stream is None:
        raise ValueError(f"No video stream found in {file_path}")

    width = int(v_stream.get("width", 0))
    height = int(v_stream.get("height", 0))
    if width <= 0 or height <= 0:
        raise ValueError(f"Malformed video stream dimensions ({width}x{height}) in {file_path}")

    fmt_duration = float(fmt.get("duration") or 0.0)
    v_duration = float(v_stream["duration"]) if v_stream.get("duration") else fmt_duration
    a_duration = float(a_stream["duration"]) if (a_stream and a_stream.get("duration")) else None
    duration_s = fmt_duration or v_duration

    fps = _parse_fps(v_stream.get("avg_frame_rate")) or _parse_fps(v_stream.get("r_frame_rate")) or 30.0
    v_codec = (v_stream.get("codec_name") or "").lower() or None
    a_codec = (a_stream.get("codec_name") or "").lower() if a_stream else None
    pix_fmt = (v_stream.get("pix_fmt") or "").lower() or None

    ext = file_path.suffix.lower()
    is_8bit = pix_fmt is None or ("10" not in pix_fmt and "12" not in pix_fmt)
    audio_ok = (a_stream is None) or (a_codec in _BROWSER_AUDIO_CODECS)
    browser_compatible = (
        ext in _BROWSER_CONTAINERS
        and (v_codec in _BROWSER_VIDEO_CODECS)
        and is_8bit
        and audio_ok
    )

    embedded_subs: list[EmbeddedSubtitleStream] = []
    for sub_idx, s in enumerate(s_streams):
        sc = (s.get("codec_name") or "").lower()
        if sc in _TEXT_SUB_CODECS:
            tags = s.get("tags") or {}
            embedded_subs.append(
                EmbeddedSubtitleStream(
                    stream_index=sub_idx,
                    codec=sc,
                    language=(tags.get("language") or "").lower() or None,
                    title=tags.get("title"),
                )
            )

    return ProbeResult(
        file_path=str(file_path),
        filename=file_path.name,
        fingerprint=compute_file_fingerprint(file_path),
        file_size_bytes=file_path.stat().st_size,
        duration_s=duration_s,
        width=width,
        height=height,
        fps=round(fps, 4),
        video_codec=v_codec,
        audio_codec=a_codec,
        has_audio=a_stream is not None,
        audio_stream_count=len(a_streams),
        audio_sample_rate=int(a_stream["sample_rate"]) if (a_stream and a_stream.get("sample_rate")) else None,
        audio_channels=int(a_stream["channels"]) if (a_stream and a_stream.get("channels")) else None,
        pixel_format=pix_fmt,
        browser_compatible=browser_compatible,
        embedded_subtitles=embedded_subs,
        video_duration_s=v_duration,
        audio_duration_s=a_duration,
    )


def extract_best_embedded_subtitle(video_path: str | Path, output_srt: Path) -> Path | None:
    """
    Extract the preferred embedded text subtitle track (English first, else first
    text track) from an MKV/MP4 container into a local .srt file (~0.7s).
    """
    probe = probe_media(video_path)
    if not probe.embedded_subtitles:
        return None

    chosen = next(
        (s for s in probe.embedded_subtitles if s.language in ("eng", "en")),
        probe.embedded_subtitles[0],
    )
    output_srt.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-map",
        f"0:s:{chosen.stream_index}",
        "-c:s",
        "srt",
        str(output_srt),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if proc.returncode != 0 or not output_srt.exists() or output_srt.stat().st_size == 0:
        output_srt.unlink(missing_ok=True)
        return None
    return output_srt
