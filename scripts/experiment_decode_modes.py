from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from veil.detectors.synthetic_adapter import SyntheticMarkerDetector
from veil.evaluation import GroundTruthAnnotation, evaluate_predictions_against_annotations
from veil.media.probe import probe_media
from veil.processing.merger import merge_visual_detections


# Ground-truth events spanning short flashes (0.3s, 0.5s, 0.8s), rapid motion,
# scene-cut adjacent events, and normal multi-second spans.
GROUND_TRUTH = [
    GroundTruthAnnotation("test_marker", 1.2, 1.5),   # 0.30s flash
    GroundTruthAnnotation("test_marker", 4.0, 4.5),   # 0.50s short event
    GroundTruthAnnotation("test_marker", 7.1, 7.9),   # 0.80s short event
    GroundTruthAnnotation("test_marker", 11.0, 13.0), # 2.00s moving event
    GroundTruthAnnotation("test_marker", 15.6, 17.8), # 2.20s across scene cut at 16.0s? No: 15.0..15.9 right before cut at 16.0
    GroundTruthAnnotation("test_marker", 19.5, 22.5), # 3.00s moving event
    GroundTruthAnnotation("test_marker", 25.0, 25.4), # 0.40s flash
    GroundTruthAnnotation("test_marker", 28.0, 31.0), # 3.00s moving event
]
# Fix event #5 to end cleanly before scene cut at 16.0s for clean scene-cut adjacency testing
GROUND_TRUTH[4] = GroundTruthAnnotation("test_marker", 15.0, 15.9)
SCENE_CUTS = [16.0]


def generate_hevc_bframe_mkv(out_path: Path, duration_s: int = 34) -> Path:
    """
    Generate a lawful 34s 1280x720 @ 24fps HEVC 10-bit MKV with B-frames (x265 default
    4 B-frames), dual audio tracks, and embedded SRT subtitles to realistically test
    `-skip_frame noref` vs full decoding.
    """
    raw = out_path.with_suffix(".raw.mp4")
    srt = out_path.with_suffix(".srt")
    w, h, fps = 1280, 720, 24

    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for i in range(duration_s * fps):
            t = i / float(fps)
            bg = (55, 35, 25) if t < 16.0 else (30, 88, 42)
            frame = np.full((h, w, 3), bg, dtype=np.uint8)
            for idx, gt in enumerate(GROUND_TRUTH):
                if gt.start_s <= t <= gt.end_s:
                    frac = (t - gt.start_s) / max(0.05, gt.end_s - gt.start_s)
                    x = int(140 + frac * 520) if (idx % 2 == 1) else 420
                    y = 220
                    cv2.rectangle(frame, (x, y), (x + 180, y + 140), (255, 0, 255), -1)
            writer.write(frame)
    finally:
        writer.release()

    srt.write_text(
        "1\n00:00:02,000 --> 00:00:03,800\nClean subtitle line one.\n\n"
        "2\n00:00:10,000 --> 00:00:11,500\nLine with bleepword inside.\n\n"
        "3\n00:00:24,000 --> 00:00:26,000\nClean closing subtitle.\n",
        encoding="utf-8",
    )

    # Encode as 10-bit HEVC with explicit B-frames (bframes=4) in MKV + 2 audio streams + embedded SRT
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-r", str(fps), "-i", str(raw),
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration_s}",
        "-f", "lavfi", "-i", f"sine=frequency=660:sample_rate=48000:duration={duration_s}",
        "-i", str(srt),
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0", "-map", "3:s:0",
        "-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "bframes=4:keyint=48:log-level=error",
        "-pix_fmt", "yuv420p10le",
        "-c:a", "aac", "-ac", "2", "-b:a", "128k",
        "-c:s", "srt",
        "-metadata:s:a:0", "language=ger",
        "-metadata:s:a:1", "language=eng",
        "-metadata:s:s:0", "language=eng",
        "-t", str(duration_s), str(out_path),
    ]
    subprocess.run(cmd, check=True)
    raw.unlink(missing_ok=True)
    srt.unlink(missing_ok=True)
    return out_path


def scan_ffmpeg(
    video_path: Path,
    duration_s: float,
    sample_fps: float,
    skip_noref: bool,
    start_s: float = 0.0,
    end_s: float | None = None,
):
    det = SyntheticMarkerDetector(min_area_px=120)
    scan_w, scan_h = 320, 180
    frame_bytes = scan_w * scan_h * 3
    cmd = ["ffmpeg", "-v", "error"]
    if skip_noref:
        cmd.extend(["-skip_frame", "noref"])
    if start_s > 0:
        cmd.extend(["-ss", f"{start_s:.3f}"])
    cmd.extend(["-threads", "0", "-i", str(video_path)])
    if end_s is not None:
        cmd.extend(["-t", f"{max(0.1, end_s - start_s):.3f}"])
    cmd.extend([
        "-an", "-sn",
        "-vf", f"fps={sample_fps:.4f},scale={scan_w}:{scan_h}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ])
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    raw_dets = []
    idx = 0
    while True:
        buf = proc.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        fr = np.frombuffer(buf, dtype=np.uint8).reshape((scan_h, scan_w, 3)).copy()
        ts = round(min(duration_s, start_s + (idx + 0.5) / sample_fps), 3)
        dets = det.detect_frame(fr, ts, idx, min_confidence=0.5)
        for d in dets:
            if d.box:
                bx, by, bw, bh = d.box
                d.box = (bx * 4, by * 4, bw * 4, bh * 4)
        raw_dets.extend(dets)
        idx += 1
    proc.stdout.close()
    proc.wait()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return raw_dets, idx, round(elapsed_ms, 1)


def compute_boundary_mae_ms(events, gts):
    errs = []
    for g in gts:
        matches = [e for e in events if min(e.end_s, g.end_s) - max(e.start_s, g.start_s) > 0]
        if matches:
            best = max(matches, key=lambda e: min(e.end_s, g.end_s) - max(e.start_s, g.start_s))
            errs.append((abs(best.start_s - g.start_s) + abs(best.end_s - g.end_s)) * 500.0)
    return round(sum(errs) / len(errs), 1) if errs else None


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="veil_exp_dec_") as tmp:
        mkv = generate_hevc_bframe_mkv(Path(tmp) / "hevc_bframe.mkv", duration_s=34)
        p = probe_media(mkv)
        results = []

        for sample_fps in (0.5, 1.0, 2.0, 4.0):
            for skip_noref in (False, True):
                raw_dets, n_frames, elapsed_ms = scan_ffmpeg(mkv, p.duration_s, sample_fps, skip_noref)
                events = merge_visual_detections(
                    detections=raw_dets,
                    media_id="exp",
                    run_id="r",
                    source_model="synthetic_marker",
                    duration_s=p.duration_s,
                    frame_width=p.width,
                    frame_height=p.height,
                    sample_fps=sample_fps,
                    min_confidence=0.5,
                    max_gap_s=0.8,
                    pad_s=0.1,
                    scene_boundaries=SCENE_CUTS,
                )
                ev_rep = evaluate_predictions_against_annotations(
                    events, GROUND_TRUTH, p.duration_s, iou_match_threshold=0.15
                )["per_category"]["test_marker"]
                mae_ms = compute_boundary_mae_ms(events, GROUND_TRUTH)
                results.append({
                    "sample_fps": sample_fps,
                    "skip_noref": skip_noref,
                    "elapsed_ms": elapsed_ms,
                    "frames": n_frames,
                    "tp": ev_rep["tp"],
                    "fn_missed": ev_rep["fn"],
                    "fp": ev_rep["fp"],
                    "recall": ev_rep["recall"],
                    "temporal_coverage": ev_rep["temporal_coverage"],
                    "mean_iou": ev_rep["mean_matched_iou"],
                    "boundary_mae_ms": mae_ms,
                })

        # Test adaptive 2nd-pass refinement on top of 1.5 fps skip_noref
        raw_p1, n1, ms1 = scan_ffmpeg(mkv, p.duration_s, 1.5, skip_noref=True)
        ev_p1 = merge_visual_detections(
            raw_p1, "exp", "r", "synthetic_marker", p.duration_s, p.width, p.height,
            sample_fps=1.5, min_confidence=0.5, max_gap_s=0.8, pad_s=0.1, scene_boundaries=SCENE_CUTS,
        )
        # Refine windows around detected events + scene cuts at 4.0 FPS full decode (no skip_noref)
        windows = [(max(0.0, e.start_s - 0.6), min(p.duration_s, e.end_s + 0.6)) for e in ev_p1]
        for sc in SCENE_CUTS:
            windows.append((max(0.0, sc - 1.2), min(p.duration_s, sc + 1.2)))
        # Merge windows
        windows.sort()
        merged_w = []
        for s, e in windows:
            if merged_w and s <= merged_w[-1][1] + 0.2:
                merged_w[-1] = (merged_w[-1][0], max(merged_w[-1][1], e))
            else:
                merged_w.append((s, e))

        refined_dets = list(raw_p1)
        refine_ms = 0.0
        for s, e in merged_w:
            rd, _, rms = scan_ffmpeg(mkv, p.duration_s, 4.0, skip_noref=False, start_s=s, end_s=e)
            refined_dets.extend(rd)
            refine_ms += rms

        ev_refined = merge_visual_detections(
            refined_dets, "exp", "r", "synthetic_marker", p.duration_s, p.width, p.height,
            sample_fps=4.0, min_confidence=0.5, max_gap_s=0.6, pad_s=0.05, scene_boundaries=SCENE_CUTS,
        )
        rep_p1 = evaluate_predictions_against_annotations(ev_p1, GROUND_TRUTH, p.duration_s, 0.15)["per_category"]["test_marker"]
        rep_ref = evaluate_predictions_against_annotations(ev_refined, GROUND_TRUTH, p.duration_s, 0.15)["per_category"]["test_marker"]

        out = {
            "fixture": {"duration_s": p.duration_s, "codec": p.video_codec, "pix_fmt": p.pixel_format, "gt_events": len(GROUND_TRUTH)},
            "sweep": results,
            "adaptive_refine_1_5fps": {
                "pass1_ms": ms1,
                "refine_ms": round(refine_ms, 1),
                "total_ms": round(ms1 + refine_ms, 1),
                "pass1_recall": rep_p1["recall"],
                "pass1_coverage": rep_p1["temporal_coverage"],
                "pass1_iou": rep_p1["mean_matched_iou"],
                "pass1_mae_ms": compute_boundary_mae_ms(ev_p1, GROUND_TRUTH),
                "refined_recall": rep_ref["recall"],
                "refined_coverage": rep_ref["temporal_coverage"],
                "refined_iou": rep_ref["mean_matched_iou"],
                "refined_mae_ms": compute_boundary_mae_ms(ev_refined, GROUND_TRUTH),
            },
        }
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
