from __future__ import annotations

import json
import subprocess
import time
import uuid
from pathlib import Path

from veil.config import EXPORT_DIR
from veil.export.subtitles import remap_and_redact_subtitles
from veil.media.probe import probe_media
from veil.models import (
    EditManifest,
    ExportResult,
    MediaItem,
    PolicyAction,
    TrackedBox,
    VisualOperation,
)


def _group_boxes_for_ffmpeg(
    op: VisualOperation,
    frame_w: int,
    frame_h: int,
    max_segments: int = 24,
) -> list[tuple[float, float, int, int, int, int]]:
    """
    Convert TrackedBox keyframes into piecewise-constant (t0, t1, x, y, w, h)
    segments bounded to [0, frame_w] x [0, frame_h] so FFmpeg filtergraphs remain
    compact and fast while tracking moving regions.
    """
    if not op.regions:
        return [(op.start_s, op.end_s, 0, 0, frame_w, frame_h)]

    boxes: list[TrackedBox] = sorted(op.regions, key=lambda b: b.timestamp_s)
    # Downsample if very dense
    if len(boxes) > max_segments:
        stride = max(1, len(boxes) // max_segments)
        boxes = boxes[::stride] + ([boxes[-1]] if boxes[-1] != boxes[::stride][-1] else [])

    segments: list[tuple[float, float, int, int, int, int]] = []
    for i, b in enumerate(boxes):
        t0 = op.start_s if i == 0 else max(op.start_s, (boxes[i - 1].timestamp_s + b.timestamp_s) / 2.0)
        t1 = op.end_s if i == len(boxes) - 1 else min(op.end_s, (b.timestamp_s + boxes[i + 1].timestamp_s) / 2.0)
        if t1 <= t0:
            continue
        x = max(0, min(b.x, frame_w - 4))
        y = max(0, min(b.y, frame_h - 4))
        w = max(4, min(b.w, frame_w - x))
        h = max(4, min(b.h, frame_h - y))
        # Ensure even dimensions for yuv420p boxblur stability
        w = max(4, w - (w % 2))
        h = max(4, h - (h % 2))
        segments.append((round(t0, 3), round(t1, 3), x, y, w, h))

    return segments or [(op.start_s, op.end_s, 0, 0, frame_w, frame_h)]


def build_ffmpeg_filtergraph(
    media: MediaItem,
    manifest: EditManifest,
) -> tuple[str, str, str | None]:
    """
    Build a deterministic FFmpeg filter_complex graph implementing:
      1. Visual masking (blur_region, cover_region, obscure_frame)
      2. Audio filtering (mute_audio, bleep_audio)
      3. Interval skipping via trim/atrim + setpts/asetpts + concat (preserving A/V sync)
    Returns (filter_complex, video_out_label, audio_out_label_or_None).
    """
    chains: list[str] = []
    v_label = "0:v"
    v_idx = 0

    # --- 1. Visual operations on original timeline ---
    for op in manifest.visual_ops:
        if op.action == PolicyAction.OBSCURE_FRAME:
            lr = max(4, min(op.blur_strength, media.width // 6, media.height // 6))
            cr = max(2, min(lr // 2, media.width // 12, media.height // 12))
            nxt = f"v{v_idx}"
            v_idx += 1
            chains.append(
                f"[{v_label}]boxblur=luma_radius={lr}:luma_power=2:chroma_radius={cr}:chroma_power=1"
                f":enable='between(t,{op.start_s:.3f},{op.end_s:.3f})'[{nxt}]"
            )
            v_label = nxt
            continue

        segs = _group_boxes_for_ffmpeg(op, media.width, media.height)
        if op.action == PolicyAction.COVER_REGION:
            for t0, t1, x, y, w, h in segs:
                nxt = f"v{v_idx}"
                v_idx += 1
                chains.append(
                    f"[{v_label}]drawbox=x={x}:y={y}:w={w}:h={h}:color={op.cover_color}@1.0:t=fill"
                    f":enable='between(t,{t0:.3f},{t1:.3f})'[{nxt}]"
                )
                v_label = nxt
        elif op.action == PolicyAction.BLUR_REGION:
            for t0, t1, x, y, w, h in segs:
                base_lbl = f"vb{v_idx}"
                crop_lbl = f"vc{v_idx}"
                blur_lbl = f"vbl{v_idx}"
                nxt = f"v{v_idx}"
                v_idx += 1
                lr = max(2, min(op.blur_strength, w // 4, h // 4))
                cr = max(1, min(lr // 2, w // 8, h // 8))
                chains.append(f"[{v_label}]split=2[{base_lbl}][{crop_lbl}]")
                chains.append(
                    f"[{crop_lbl}]crop={w}:{h}:{x}:{y},"
                    f"boxblur=luma_radius={lr}:luma_power=2:chroma_radius={cr}:chroma_power=1[{blur_lbl}]"
                )
                chains.append(
                    f"[{base_lbl}][{blur_lbl}]overlay={x}:{y}:enable='between(t,{t0:.3f},{t1:.3f})'[{nxt}]"
                )
                v_label = nxt

    # --- 2. Audio operations on original timeline ---
    a_label: str | None = "0:a" if media.has_audio else None
    a_idx = 0
    if media.has_audio and manifest.audio_ops:
        mute_exprs = [f"between(t,{op.start_s:.3f},{op.end_s:.3f})" for op in manifest.audio_ops]
        mute_cond = "+".join(mute_exprs)
        muted_lbl = f"a{a_idx}"
        a_idx += 1
        chains.append(f"[{a_label}]volume=0:enable='{mute_cond}'[{muted_lbl}]")
        a_label = muted_lbl

        bleep_ops = [op for op in manifest.audio_ops if op.action == PolicyAction.BLEEP_AUDIO]
        if bleep_ops:
            sr = media.audio_sample_rate or 48000
            freq = bleep_ops[0].bleep_freq_hz
            bleep_cond = "+".join(f"between(t,{op.start_s:.3f},{op.end_s:.3f})" for op in bleep_ops)
            tone_lbl = f"tone{a_idx}"
            mix_lbl = f"a{a_idx}"
            a_idx += 1
            chains.append(
                f"sine=frequency={freq}:sample_rate={sr}:duration={media.duration_s:.3f},"
                f"aformat=channel_layouts={'stereo' if (media.audio_channels or 2) >= 2 else 'mono'},"
                f"volume='if({bleep_cond},0.22,0)':eval=frame[{tone_lbl}]"
            )
            chains.append(
                f"[{a_label}][{tone_lbl}]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[{mix_lbl}]"
            )
            a_label = mix_lbl

    # --- 3. Interval skipping (keep_segments concat) ---
    if manifest.skip_intervals and manifest.keep_segments:
        k = len(manifest.keep_segments)
        if k == 1:
            seg = manifest.keep_segments[0]
            v_out = "vout"
            chains.append(f"[{v_label}]trim=start={seg.start_s:.3f}:end={seg.end_s:.3f},setpts=PTS-STARTPTS[{v_out}]")
            v_label = v_out
            if a_label is not None:
                a_out = "aout"
                chains.append(
                    f"[{a_label}]atrim=start={seg.start_s:.3f}:end={seg.end_s:.3f},asetpts=PTS-STARTPTS[{a_out}]"
                )
                a_label = a_out
        else:
            v_splits = "".join(f"[vs{i}]" for i in range(k))
            chains.append(f"[{v_label}]split={k}{v_splits}")
            if a_label is not None:
                a_splits = "".join(f"[as{i}]" for i in range(k))
                chains.append(f"[{a_label}]asplit={k}{a_splits}")

            concat_inputs: list[str] = []
            for i, seg in enumerate(manifest.keep_segments):
                chains.append(
                    f"[vs{i}]trim=start={seg.start_s:.3f}:end={seg.end_s:.3f},setpts=PTS-STARTPTS[vt{i}]"
                )
                concat_inputs.append(f"[vt{i}]")
                if a_label is not None:
                    chains.append(
                        f"[as{i}]atrim=start={seg.start_s:.3f}:end={seg.end_s:.3f},asetpts=PTS-STARTPTS[at{i}]"
                    )
                    concat_inputs.append(f"[at{i}]")

            if a_label is not None:
                chains.append(f"{''.join(concat_inputs)}concat=n={k}:v=1:a=1[vout][aout]")
                v_label, a_label = "vout", "aout"
            else:
                chains.append(f"{''.join(concat_inputs)}concat=n={k}:v=1:a=0[vout]")
                v_label = "vout"
    else:
        # Ensure we always produce a named output pad if filtergraph is non-empty
        if chains:
            if v_label == "0:v":
                chains.append("[0:v]null[vout]")
                v_label = "vout"
            if a_label == "0:a":
                chains.append("[0:a]anull[aout]")
                a_label = "aout"

    return ";".join(chains), v_label, a_label


def render_filtered_export(
    media: MediaItem,
    manifest: EditManifest,
    output_dir: Path | None = None,
    output_filename: str | None = None,
) -> ExportResult:
    """
    Render a non-destructive filtered video export + manifest JSON + remapped
    subtitles (if present), then probe the output to verify A/V synchronization.
    """
    out_dir = output_dir or EXPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    export_id = str(uuid.uuid4())[:8]
    stem = Path(media.filename).stem
    video_name = output_filename or f"{stem}_veil_{export_id}.mp4"
    output_video = (out_dir / video_name).resolve()
    manifest_path = (out_dir / f"{output_video.stem}_manifest.json").resolve()

    if not manifest.keep_segments:
        raise ValueError("Policy skips the entire video; at least one kept segment is required to export.")

    filter_complex, v_label, a_label = build_ffmpeg_filtergraph(media, manifest)

    cmd = ["ffmpeg", "-y", "-i", media.file_path]
    if filter_complex:
        cmd.extend(["-filter_complex", filter_complex, "-map", f"[{v_label}]"])
        if a_label is not None:
            cmd.extend(["-map", f"[{a_label}]"])
    else:
        cmd.extend(["-map", "0:v:0"])
        if media.has_audio:
            cmd.extend(["-map", "0:a:0"])

    cmd.extend([
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
    ])
    if media.has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    cmd.extend(["-movflags", "+faststart", str(output_video)])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    render_time_s = round(time.perf_counter() - t0, 3)

    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg export failed ({proc.returncode}): {proc.stderr[-1500:]}")

    # Save non-destructive manifest JSON
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    # Remap & redact external subtitles if attached
    output_sub_path: str | None = None
    if media.subtitle_path and Path(media.subtitle_path).exists():
        sub_ext = Path(media.subtitle_path).suffix or ".srt"
        sub_out = (out_dir / f"{output_video.stem}{sub_ext}").resolve()
        remap_and_redact_subtitles(media.subtitle_path, sub_out, manifest)
        output_sub_path = str(sub_out)

    # Probe exported file for A/V sync verification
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
        manifest=manifest,
    )
