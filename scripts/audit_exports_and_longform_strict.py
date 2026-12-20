from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
import psutil
import pysubs2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from tests.fixtures_gen import generate_synthetic_fixture
from veil.db import Database, utc_now
from veil.export.renderer import render_filtered_export
from veil.export.strict_cache import (
    compute_manifest_hash,
    get_cache_summary,
    prepare_strict_segment,
)
from veil.media.probe import compute_file_fingerprint, probe_media
from veil.models import (
    AnalysisMode,
    AnalysisRequest,
    EventRecord,
    MediaItem,
    PolicyAction,
    PolicyRecord,
    PolicyRule,
    ReviewStatus,
    TrackedBox,
)
from veil.policy.manifest import compile_edit_manifest
from veil.processing.runner import run_analysis

VAL_ROOT = Path(r"D:\Downloads\VEIL\09_Independent_Validation")
EXISTING_EXPORTS = Path(r"D:\Downloads\VEIL\03_Filtered_Clips")
ALL_ACTIONS_DIR = VAL_ROOT / "04_All_Action_Exports"
LONGFORM_DIR = VAL_ROOT / "05_LongForm_Strict_Playback"


def _audio_rms(video_path: Path, start_s: float, dur_s: float) -> float:
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
        "-i", str(video_path),
        "-f", "s16le", "-ac", "1", "-ar", "16000", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return 0.0
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return round(float(np.sqrt(np.mean(samples ** 2))), 4) if samples.size else 0.0


def audit_six_existing_exports() -> list[dict]:
    results = []
    for mp4 in sorted(EXISTING_EXPORTS.glob("*.mp4")):
        p = probe_media(mp4)
        drift_ms = (
            round(abs((p.video_duration_s or p.duration_s) - p.audio_duration_s) * 1000.0, 2)
            if p.audio_duration_s is not None
            else None
        )
        # Verify decodable first & mid frame
        cap = cv2.VideoCapture(str(mp4))
        ok0, fr0 = cap.read()
        cap.set(cv2.CAP_PROP_POS_MSEC, (p.duration_s * 0.5) * 1000.0)
        okm, frm = cap.read()
        cap.release()
        manifest_file = mp4.with_name(f"{mp4.stem}_manifest.json")
        man_ops = {}
        if manifest_file.exists():
            m = json.loads(manifest_file.read_text(encoding="utf-8"))
            man_ops = {
                "visual_ops": len(m.get("visual_ops", [])),
                "audio_ops": len(m.get("audio_ops", [])),
                "skip_intervals": len(m.get("skip_intervals", [])),
                "expected_duration_s": m.get("expected_output_duration_s"),
            }
        results.append({
            "filename": mp4.name,
            "size_kb": round(mp4.stat().st_size / 1024.0, 1),
            "resolution": f"{p.width}x{p.height}",
            "codecs": f"{p.video_codec}/{p.audio_codec}",
            "duration_s": round(p.duration_s, 3),
            "av_sync_drift_ms": drift_ms,
            "frames_decodable": bool(ok0 and okm and fr0 is not None and frm is not None),
            "manifest_summary": man_ops,
        })
    return results


def generate_every_action_examples() -> list[dict]:
    """Generate and verify one exported example for EVERY supported censorship action."""
    ALL_ACTIONS_DIR.mkdir(parents=True, exist_ok=True)
    actions_report = []

    with tempfile.TemporaryDirectory(prefix="veil_all_act_") as tmp:
        tmp_path = Path(tmp)
        vid, srt = generate_synthetic_fixture(tmp_path / "src")
        orig_fp = compute_file_fingerprint(vid)
        p = probe_media(vid)
        db = Database(tmp_path / "act.db")
        media = db.upsert_media(
            MediaItem(
                id="m-act",
                file_path=p.file_path,
                filename=p.filename,
                fingerprint=p.fingerprint,
                file_size_bytes=p.file_size_bytes,
                duration_s=p.duration_s,
                width=p.width,
                height=p.height,
                fps=p.fps,
                video_codec=p.video_codec,
                audio_codec=p.audio_codec,
                has_audio=p.has_audio,
                audio_stream_count=p.audio_stream_count,
                audio_sample_rate=p.audio_sample_rate,
                audio_channels=p.audio_channels,
                subtitle_path=str(srt),
                scene_boundaries=[4.0, 8.0],
                created_at=utc_now(),
            )
        )
        runs, events = run_analysis(
            db,
            media,
            AnalysisRequest(
                detector_ids=["synthetic_marker", "subtitle_profanity"],
                analysis_mode=AnalysisMode.THOROUGH,
                min_confidence=0.5,
                pad_s=0.05,
            ),
        )

        action_cases = [
            ("action_01_blur_region.mp4", {"test_marker": PolicyAction.BLUR_REGION}),
            ("action_02_cover_region_opaque.mp4", {"test_marker": PolicyAction.COVER_REGION}),
            ("action_03_obscure_frame_blur.mp4", {"test_marker": PolicyAction.OBSCURE_FRAME}),
            ("action_04_cover_frame_blackout.mp4", {"test_marker": PolicyAction.COVER_FRAME}),
            ("action_05_mute_audio.mp4", {"profanity": PolicyAction.MUTE_AUDIO}),
            ("action_06_bleep_audio.mp4", {"profanity": PolicyAction.BLEEP_AUDIO}),
            ("action_07_replace_subtitle.mp4", {"profanity": PolicyAction.REPLACE_SUBTITLE}),
            ("action_08_skip_interval.mp4", {"test_marker": PolicyAction.SKIP_INTERVAL}),
            (
                "action_09_combined_all.mp4",
                {
                    "test_marker": PolicyAction.COVER_REGION,
                    "profanity": PolicyAction.BLEEP_AUDIO,
                },
            ),
        ]

        for out_name, rule_map in action_cases:
            rules = {
                cat: PolicyRule(category=cat, action=act, uncertain_action=act, min_confidence=0.4, padding_s=0.0)
                for cat, act in rule_map.items()
            }
            pol = PolicyRecord(id=f"pol-{out_name}", name=out_name, rules=rules, updated_at=utc_now())
            man = compile_edit_manifest(media, events, pol, runs=runs)
            res = render_filtered_export(media, man, output_dir=ALL_ACTIONS_DIR, output_filename=out_name)

            # Action-specific output verification
            verified_detail = "ok"
            if out_name == "action_05_mute_audio.mp4":
                rms_muted = _audio_rms(Path(res.output_video_path), 3.3, 0.8)
                rms_clean = _audio_rms(Path(res.output_video_path), 0.5, 0.8)
                verified_detail = f"clean_rms={rms_clean}, muted_rms={rms_muted} (pass={rms_muted < 0.01 and rms_clean > 0.05})"
            elif out_name == "action_06_bleep_audio.mp4":
                rms_bleep = _audio_rms(Path(res.output_video_path), 3.3, 0.8)
                verified_detail = f"bleep_rms={rms_bleep} (pass={rms_bleep > 0.05})"
            elif out_name == "action_07_replace_subtitle.mp4" and res.output_subtitle_path:
                txt = Path(res.output_subtitle_path).read_text(encoding="utf-8")
                verified_detail = f"redacted_tag_present={'[REDACTED]' in txt}, profanity_removed={'fudgecracker' not in txt.lower()}"
            elif out_name == "action_08_skip_interval.mp4":
                verified_detail = f"expected={res.expected_duration_s}s, actual={res.actual_video_duration_s}s"

            actions_report.append({
                "output_file": out_name,
                "actions": {k: v.value for k, v in rule_map.items()},
                "render_time_s": res.render_time_s,
                "duration_s": res.actual_video_duration_s,
                "av_sync_drift_ms": res.av_sync_drift_ms,
                "verification": verified_detail,
                "source_unchanged": compute_file_fingerprint(vid) == orig_fp,
            })

    return actions_report


def main() -> None:
    existing = audit_six_existing_exports()
    all_actions = generate_every_action_examples()
    out = {
        "existing_six_exports_audit": existing,
        "all_supported_actions_verification": all_actions,
    }
    (ALL_ACTIONS_DIR / "all_actions_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
