from __future__ import annotations

import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
import cv2
import numpy as np

from veil.config import EXPORT_DIR
from veil.export.subtitles import remap_and_redact_subtitles
from veil.media.probe import probe_media
from veil.models import (
    EditManifest,
    ExportResult,
    MediaItem,
    PolicyAction,
    TrackedBox,
    VisualMethod,
    VisualOperation,
    VisualTarget,
)
from veil.processing.tracker import expand_tracked_box

_NAMED_BGR_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "gray": (96, 96, 96),
    "grey": (96, 96, 96),
    "red": (40, 40, 220),
    "blue": (220, 80, 40),
    "green": (60, 180, 60),
}


def _parse_bgr_color(color_name: str) -> tuple[int, int, int]:
    c = color_name.strip().lower()
    if c in _NAMED_BGR_COLORS:
        return _NAMED_BGR_COLORS[c]
    if c.startswith("#") and len(c) == 7:
        try:
            r = int(c[1:3], 16)
            g = int(c[3:5], 16)
            b = int(c[5:7], 16)
            return (b, g, r)
        except ValueError:
            pass
    return (0, 0, 0)


def _interpolate_box_at(
    op: VisualOperation,
    t: float,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """Return (x, y, w, h) at exact timestamp t via linear interpolation + margin."""
    if not op.regions:
        return (0, 0, frame_w, frame_h)

    boxes: list[TrackedBox] = op.regions
    if t <= boxes[0].timestamp_s:
        chosen = boxes[0]
    elif t >= boxes[-1].timestamp_s:
        chosen = boxes[-1]
    else:
        chosen = boxes[-1]
        for i in range(len(boxes) - 1):
            a, b = boxes[i], boxes[i + 1]
            if a.timestamp_s <= t <= b.timestamp_s:
                dt = b.timestamp_s - a.timestamp_s
                if dt <= 1e-4:
                    chosen = a
                else:
                    alpha = (t - a.timestamp_s) / dt
                    chosen = TrackedBox(
                        timestamp_s=t,
                        x=int(round(a.x + (b.x - a.x) * alpha)),
                        y=int(round(a.y + (b.y - a.y) * alpha)),
                        w=int(round(a.w + (b.w - a.w) * alpha)),
                        h=int(round(a.h + (b.h - a.h) * alpha)),
                        confidence=a.confidence,
                        interpolated=True,
                    )
                break

    expanded = expand_tracked_box(
        chosen,
        margin_pct=op.region_margin_pct,
        margin_px=op.region_margin_px,
        frame_width=frame_w,
        frame_height=frame_h,
    )
    return (expanded.x, expanded.y, expanded.w, expanded.h)


def _pixelate_roi(roi: np.ndarray, strength: int) -> np.ndarray:
    """True mosaic pixelation: downscale ROI by block size and nearest-neighbor upscale."""
    rh, rw = roi.shape[:2]
    if rh < 4 or rw < 4:
        return roi
    block = max(6, int(round(strength * 0.65)))
    small_w = max(2, rw // block)
    small_h = max(2, rh // block)
    small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)


def _blend_feathered_roi(orig_roi: np.ndarray, filtered_roi: np.ndarray) -> np.ndarray:
    """
    Blend a blurred/pixelated ROI onto the frame with a soft feathered rounded-ellipse
    alpha mask: the inner ~82% stays 100% censored while the outer ~9% border feathers
    smoothly into surrounding pixels (eliminating harsh rectangular box seams).
    """
    rh, rw = orig_roi.shape[:2]
    if rh < 16 or rw < 16:
        return filtered_roi
    mask = np.zeros((rh, rw), dtype=np.float32)
    pad_x = max(2, int(round(rw * 0.08)))
    pad_y = max(2, int(round(rh * 0.08)))
    cv2.rectangle(mask, (pad_x, pad_y), (max(pad_x + 1, rw - pad_x - 1), max(pad_y + 1, rh - pad_y - 1)), 1.0, -1)
    k = max(5, (min(pad_x, pad_y) * 2 + 1) | 1)
    k = min(k, (min(rh, rw) // 2) | 1)
    if k >= 3:
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    alpha = mask[:, :, np.newaxis]
    blended = filtered_roi.astype(np.float32) * alpha + orig_roi.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


_RENDER_METHOD_STRENGTH: dict[VisualMethod, int] = {
    VisualMethod.NONE: 0,
    VisualMethod.BLUR: 1,
    VisualMethod.PIXELATE: 2,
    VisualMethod.OPAQUE_HIDE: 3,
    VisualMethod.BLACKOUT: 4,
}


def apply_visual_ops_to_frame(
    frame: np.ndarray,
    t: float,
    visual_ops: list[VisualOperation],
) -> np.ndarray:
    """
    Canonical frame-level visual composition at timestamp t:
    - Evaluates dominance so a full-frame BLACKOUT/OPAQUE_HIDE immediately conceals the
      frame without stacking redundant blurs/regions.
    - Orders surviving ops by ascending protection strength (BLUR -> PIXELATE -> OPAQUE_HIDE
      -> BLACKOUT) so a weaker blur can never weaken or overwrite opaque coverage.
    """
    h, w = frame.shape[:2]
    active: list[tuple[int, VisualTarget, VisualMethod, VisualOperation]] = []
    best_full_strength = 0
    best_full_op: tuple[VisualMethod, VisualOperation] | None = None

    for op in visual_ops:
        if t < op.start_s or t > op.end_s:
            continue
        method = op.method or (
            VisualMethod.BLACKOUT if op.action == PolicyAction.COVER_FRAME
            else VisualMethod.OPAQUE_HIDE if op.action in (PolicyAction.COVER_REGION, PolicyAction.COVER_PERSON)
            else VisualMethod.BLUR
        )
        target = op.target or (
            VisualTarget.ENTIRE_FRAME if op.action in (PolicyAction.COVER_FRAME, PolicyAction.OBSCURE_FRAME)
            else VisualTarget.SENSITIVE_REGIONS
        )
        strength = _RENDER_METHOD_STRENGTH.get(method, 1)
        if strength <= 0:
            continue
        if target == VisualTarget.ENTIRE_FRAME:
            if strength > best_full_strength:
                best_full_strength = strength
                best_full_op = (method, op)
        else:
            active.append((strength, target, method, op))

    # Fast-path dominance: full-frame blackout or opaque hide completely conceals the frame
    if best_full_op is not None and best_full_strength >= _RENDER_METHOD_STRENGTH[VisualMethod.OPAQUE_HIDE]:
        f_method, f_op = best_full_op
        if f_method == VisualMethod.BLACKOUT:
            frame[:, :] = (0, 0, 0)
        else:
            frame[:, :] = _parse_bgr_color(f_op.cover_color)
        return frame

    # Apply strongest full-frame blur/pixelate first (if any)
    if best_full_op is not None:
        f_method, f_op = best_full_op
        if f_method == VisualMethod.PIXELATE:
            frame = _pixelate_roi(frame, f_op.blur_strength)
        elif f_method == VisualMethod.BLUR:
            k = max(31, (f_op.blur_strength * 2) | 1)
            k = min(k, (min(w, h) // 2) | 1)
            frame = cv2.GaussianBlur(frame, (k, k), 0)

    # Only apply region ops strictly stronger than any active full-frame op (or when no full-frame op exists)
    active.sort(key=lambda item: item[0])
    for strength, _target, method, op in active:
        if best_full_strength > 0 and strength <= best_full_strength:
            continue
        x, y, bw, bh = _interpolate_box_at(op, t, w, h)
        x1 = max(0, min(x, w - 1))
        y1 = max(0, min(y, h - 1))
        x2 = max(x1 + 1, min(x + bw, w))
        y2 = max(y1 + 1, min(y + bh, h))

        if method == VisualMethod.BLACKOUT:
            frame[y1:y2, x1:x2] = (0, 0, 0)
        elif method == VisualMethod.OPAQUE_HIDE:
            frame[y1:y2, x1:x2] = _parse_bgr_color(op.cover_color)
        elif method == VisualMethod.PIXELATE:
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                pix = _pixelate_roi(roi, op.blur_strength)
                frame[y1:y2, x1:x2] = _blend_feathered_roi(roi, pix)
        elif method == VisualMethod.BLUR:
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                k = max(15, (op.blur_strength * 2) | 1)
                k = min(k, (min(roi.shape[0], roi.shape[1]) | 1))
                if k >= 3:
                    blurred = cv2.GaussianBlur(roi, (k, k), 0)
                    frame[y1:y2, x1:x2] = _blend_feathered_roi(roi, blurred)
    return frame


def build_audio_and_cut_filtergraph(
    media: MediaItem,
    manifest: EditManifest,
    video_input_idx: int = 0,
    audio_input_idx: int = 0,
) -> tuple[str, str, list[str]]:
    """
    Build a compact FFmpeg filtergraph handling:
      - Audio muting & bleeping across ALL audio streams (preserving multi-stream audio)
      - Interval skipping via trim/atrim + setpts/asetpts + concat
    Returns (filter_complex, video_out_label, list_of_audio_out_labels).
    """
    chains: list[str] = []
    v_label = f"{video_input_idx}:v:0"
    n_audio = media.audio_stream_count if media.has_audio else 0
    if media.has_audio and n_audio <= 0:
        n_audio = 1

    audio_labels: list[str] = [f"{audio_input_idx}:a:{i}" for i in range(n_audio)]

    # --- Audio ops on original timeline (applied to each audio stream) ---
    if n_audio > 0 and manifest.audio_ops:
        mute_cond = "+".join(
            f"between(t,{op.start_s:.3f},{op.end_s:.3f})" for op in manifest.audio_ops
        )
        bleep_ops = [op for op in manifest.audio_ops if op.action == PolicyAction.BLEEP_AUDIO]

        new_audio_labels: list[str] = []
        for idx, albl in enumerate(audio_labels):
            muted_lbl = f"am{idx}"
            chains.append(f"[{albl}]volume=0:enable='{mute_cond}'[{muted_lbl}]")
            cur = muted_lbl

            if bleep_ops:
                sr = media.audio_sample_rate or 48000
                freq = bleep_ops[0].bleep_freq_hz
                bleep_cond = "+".join(
                    f"between(t,{op.start_s:.3f},{op.end_s:.3f})" for op in bleep_ops
                )
                tone_lbl = f"tone{idx}"
                mix_lbl = f"ab{idx}"
                ch_layout = "stereo" if (media.audio_channels or 2) >= 2 else "mono"
                chains.append(
                    f"sine=frequency={freq}:sample_rate={sr}:duration={media.duration_s:.3f},"
                    f"aformat=channel_layouts={ch_layout},"
                    f"volume='if({bleep_cond},1.0,0)':eval=frame[{tone_lbl}]"
                )
                chains.append(
                    f"[{cur}][{tone_lbl}]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[{mix_lbl}]"
                )
                cur = mix_lbl
            new_audio_labels.append(cur)
        audio_labels = new_audio_labels

    # --- Interval skipping (keep_segments concat) ---
    if manifest.skip_intervals and manifest.keep_segments:
        k = len(manifest.keep_segments)
        if k == 1:
            seg = manifest.keep_segments[0]
            chains.append(
                f"[{v_label}]trim=start={seg.start_s:.3f}:end={seg.end_s:.3f},setpts=PTS-STARTPTS[vout]"
            )
            v_label = "vout"
            out_a_labels: list[str] = []
            for idx, albl in enumerate(audio_labels):
                out_a = f"aout{idx}"
                chains.append(
                    f"[{albl}]atrim=start={seg.start_s:.3f}:end={seg.end_s:.3f},asetpts=PTS-STARTPTS[{out_a}]"
                )
                out_a_labels.append(out_a)
            audio_labels = out_a_labels
        else:
            v_splits = "".join(f"[vs{i}]" for i in range(k))
            chains.append(f"[{v_label}]split={k}{v_splits}")
            for idx, albl in enumerate(audio_labels):
                a_splits = "".join(f"[as{idx}_{i}]" for i in range(k))
                chains.append(f"[{albl}]asplit={k}{a_splits}")

            concat_inputs: list[str] = []
            for i, seg in enumerate(manifest.keep_segments):
                chains.append(
                    f"[vs{i}]trim=start={seg.start_s:.3f}:end={seg.end_s:.3f},setpts=PTS-STARTPTS[vt{i}]"
                )
                concat_inputs.append(f"[vt{i}]")
                for idx in range(len(audio_labels)):
                    chains.append(
                        f"[as{idx}_{i}]atrim=start={seg.start_s:.3f}:end={seg.end_s:.3f},asetpts=PTS-STARTPTS[at{idx}_{i}]"
                    )
                    concat_inputs.append(f"[at{idx}_{i}]")

            out_a_labels = [f"aout{idx}" for idx in range(len(audio_labels))]
            out_pads = "[vout]" + "".join(f"[{lbl}]" for lbl in out_a_labels)
            chains.append(
                f"{''.join(concat_inputs)}concat=n={k}:v=1:a={len(audio_labels)}{out_pads}"
            )
            v_label = "vout"
            audio_labels = out_a_labels
    else:
        if chains:
            if ":" in v_label:
                chains.append(f"[{v_label}]null[vout]")
                v_label = "vout"
            final_a: list[str] = []
            for idx, albl in enumerate(audio_labels):
                if ":" in albl:
                    out_a = f"aout{idx}"
                    chains.append(f"[{albl}]anull[{out_a}]")
                    final_a.append(out_a)
                else:
                    final_a.append(albl)
            audio_labels = final_a

    return ";\n".join(chains), v_label, audio_labels


def _sanitize_output_path(
    out_dir: Path,
    media: MediaItem,
    export_id: str,
    output_filename: str | None,
) -> Path:
    """Prevent path traversal and strictly forbid overwriting the original source file."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(media.filename).stem
    raw_name = output_filename or f"{stem}_veil_{export_id}.mp4"
    # Strip any directory components to prevent traversal
    safe_name = Path(raw_name).name
    if not safe_name or safe_name in (".", ".."):
        raise ValueError("Invalid output filename")
    if not safe_name.lower().endswith((".mp4", ".mkv", ".mov")):
        safe_name = f"{safe_name}.mp4"

    resolved = (out_dir / safe_name).resolve()
    if out_dir not in resolved.parents:
        raise ValueError("Output path escapes export directory")
    if resolved == Path(media.file_path).resolve():
        raise ValueError("Refusing to overwrite original source media file")
    return resolved


def _pick_video_encoder(prefer_nvenc: bool) -> list[str]:
    if prefer_nvenc:
        check = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
        )
        if "h264_nvenc" in check.stdout:
            return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "22", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]


def render_filtered_export(
    media: MediaItem,
    manifest: EditManifest,
    output_dir: Path | None = None,
    output_filename: str | None = None,
    prefer_nvenc: bool = False,
    cancel_event: threading.Event | None = None,
    segment_window: tuple[float, float] | None = None,
) -> ExportResult:
    """
    Render a non-destructive filtered video export + manifest JSON + remapped
    subtitles (if present), then probe the output to verify A/V synchronization.

    When `segment_window=(seg_start, seg_end)` is provided (used by segmented Strict
    Playback), performs fast input-side seeking (`-ss`) so rendering a 15s chunk at
    minute 90 of a 2-hour 10-bit HEVC film takes ~1s instead of decoding from 00:00.
    """
    out_dir = (output_dir or EXPORT_DIR).resolve()
    export_id = str(uuid.uuid4())[:8]
    output_video = _sanitize_output_path(out_dir, media, export_id, output_filename)
    manifest_path = (out_dir / f"{output_video.stem}_manifest.json").resolve()

    if not manifest.keep_segments:
        raise ValueError("Policy skips the entire video; at least one kept segment is required to export.")

    seg_start_s = round(segment_window[0], 3) if segment_window else 0.0
    seg_dur_s = round(max(0.1, segment_window[1] - segment_window[0]), 3) if segment_window else None

    use_opencv_pipe = len(manifest.visual_ops) > 0
    render_mode = "opencv_mask_pipe" if use_opencv_pipe else "ffmpeg_direct"
    v_enc_args = _pick_video_encoder(prefer_nvenc)

    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="veil_exp_") as tmp:
        filter_script_path = Path(tmp) / "filtergraph.txt"
        filter_complex, v_label, audio_labels = build_audio_and_cut_filtergraph(
            media=media,
            manifest=manifest,
            video_input_idx=0,
            audio_input_idx=1 if use_opencv_pipe else 0,
        )

        cmd = ["ffmpeg", "-y", "-v", "error"]
        if use_opencv_pipe:
            cmd.extend([
                "-f", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{media.width}x{media.height}",
                "-r", f"{media.fps:.6f}",
                "-i", "pipe:0",
            ])
            if seg_start_s > 0.0:
                cmd.extend(["-ss", f"{seg_start_s:.3f}"])
            if seg_dur_s is not None:
                cmd.extend(["-t", f"{seg_dur_s:.3f}"])
            cmd.extend(["-i", media.file_path])
        else:
            if seg_start_s > 0.0:
                cmd.extend(["-ss", f"{seg_start_s:.3f}"])
            if seg_dur_s is not None:
                cmd.extend(["-t", f"{seg_dur_s:.3f}"])
            cmd.extend(["-i", media.file_path])

        if filter_complex:
            filter_script_path.write_text(filter_complex, encoding="utf-8")
            cmd.extend(["-filter_complex_script", str(filter_script_path), "-map", f"[{v_label}]"])
            for albl in audio_labels:
                cmd.extend(["-map", f"[{albl}]"])
        else:
            cmd.extend(["-map", "0:v:0"])
            if media.has_audio:
                a_in = 1 if use_opencv_pipe else 0
                cmd.extend(["-map", f"{a_in}:a"])

        cmd.extend(v_enc_args)
        if media.has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        cmd.extend(["-movflags", "+faststart", str(output_video)])

        if use_opencv_pipe:
            _run_opencv_pipe_ffmpeg(
                cmd,
                media,
                manifest.visual_ops,
                output_video,
                cancel_event,
                seg_start_s=seg_start_s,
                seg_dur_s=seg_dur_s,
            )
        else:
            _run_direct_ffmpeg(cmd, output_video, cancel_event)

    render_time_s = round(time.perf_counter() - t0, 3)

    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    output_sub_path: str | None = None
    if media.subtitle_path and Path(media.subtitle_path).exists():
        sub_ext = Path(media.subtitle_path).suffix or ".srt"
        sub_out = (out_dir / f"{output_video.stem}{sub_ext}").resolve()
        remap_and_redact_subtitles(media.subtitle_path, sub_out, manifest)
        output_sub_path = str(sub_out)

    out_probe = probe_media(output_video)
    actual_v = out_probe.video_duration_s or out_probe.duration_s
    actual_a = out_probe.audio_duration_s
    drift_ms = round(abs(actual_v - actual_a) * 1000.0, 2) if actual_a is not None else None

    return ExportResult(
        export_id=export_id,
        media_id=media.id,
        policy_id=manifest.policy_id,
        output_video_path=str(output_video),
        output_subtitle_path=output_sub_path,
        manifest_path=str(manifest_path),
        expected_duration_s=manifest.expected_output_duration_s,
        actual_video_duration_s=round(actual_v, 3),
        actual_audio_duration_s=round(actual_a, 3) if actual_a is not None else None,
        av_sync_drift_ms=drift_ms,
        render_time_s=render_time_s,
        render_mode=render_mode,
        manifest=manifest,
    )


def _run_direct_ffmpeg(
    cmd: list[str],
    output_video: Path,
    cancel_event: threading.Event | None,
) -> None:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                output_video.unlink(missing_ok=True)
                raise RuntimeError("Export cancelled by user")
            time.sleep(0.05)
        _, stderr_bytes = proc.communicate()
        if proc.returncode != 0:
            output_video.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg export failed ({proc.returncode}): {stderr_bytes.decode(errors='replace')[-1200:]}")
    finally:
        if proc.poll() is None:
            proc.kill()


def _run_opencv_pipe_ffmpeg(
    cmd: list[str],
    media: MediaItem,
    visual_ops: list[VisualOperation],
    output_video: Path,
    cancel_event: threading.Event | None,
    seg_start_s: float = 0.0,
    seg_dur_s: float | None = None,
) -> None:
    # Fast FFmpeg input-side raw decoder handles 10-bit HEVC, Unicode paths, and O(1) seeking
    dec_cmd = ["ffmpeg", "-v", "error"]
    if seg_start_s > 0.0:
        dec_cmd.extend(["-ss", f"{seg_start_s:.3f}"])
    dec_cmd.extend(["-i", media.file_path])
    if seg_dur_s is not None:
        dec_cmd.extend(["-t", f"{seg_dur_s:.3f}"])
    dec_cmd.extend([
        "-an", "-sn",
        "-vf", f"scale={media.width}:{media.height}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ])
    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert dec_proc.stdout is not None

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    native_fps = media.fps or 30.0
    frame_bytes = media.width * media.height * 3
    frame_idx = 0
    cancelled = False

    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            buf = dec_proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((media.height, media.width, 3)).copy()
            t = frame_idx / float(native_fps)
            masked = apply_visual_ops_to_frame(frame, t, visual_ops)
            try:
                proc.stdin.write(masked.tobytes())
            except BrokenPipeError:
                break
            frame_idx += 1
    finally:
        try:
            dec_proc.stdout.close()
        except Exception:
            pass
        if dec_proc.poll() is None:
            dec_proc.terminate()
            try:
                dec_proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                dec_proc.kill()
        try:
            proc.stdin.close()
        except Exception:
            pass

    if cancelled:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        output_video.unlink(missing_ok=True)
        raise RuntimeError("Export cancelled by user")

    _, stderr_bytes = proc.communicate()
    if proc.returncode != 0:
        output_video.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg masked pipe export failed ({proc.returncode}): "
            f"{stderr_bytes.decode(errors='replace')[-1200:]}"
        )
