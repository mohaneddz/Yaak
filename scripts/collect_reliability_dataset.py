from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import yt_dlp

DOW_BAT = Path(r"D:\Programs\Scripts\DOW.BAT")
OUT_ROOT = Path(r"D:\Downloads\Tests\VEIL\Reliability_Campaign\01_Datasets")

# Brand-new lawful public YouTube clips specifically targeting:
# (a) Positive non-verbal vocalization benchmarks (panting/groaning/gasping/sighs in drama & SFX)
# (b) Hard acoustic confusables (gym exercise breathing, crying, singing, laughter, pain)
# (c) Visual edge cases (lying/yoga poses, rapid cuts, low-light, animation, overlapping people)
NEW_CLIPS_SPEC = [
    # --- ACOUSTIC BENCHMARK: Positive vocalizations (groan/pant/gasp SFX & dramatic breathing) ---
    ("acoustic", "dev", "ac_pos_panting_01", "heavy panting breathing sound effect dramatic", "inappropriate_audio", "positive", "nonverbal_pant"),
    ("acoustic", "dev", "ac_pos_groan_02", "groaning sighing sound effect vocal", "inappropriate_audio", "positive", "nonverbal_groan"),
    ("acoustic", "val", "ac_pos_gasp_03", "woman gasping breathing heavily sound effect", "inappropriate_audio", "positive", "nonverbal_gasp"),
    ("acoustic", "heldout_test", "ac_pos_pant_04", "fast heavy panting gasping vocal sound effect", "inappropriate_audio", "positive", "nonverbal_pant"),
    ("acoustic", "heldout_test", "ac_pos_groan_05", "deep groan moan vocal sound effect", "inappropriate_audio", "positive", "nonverbal_groan"),

    # --- ACOUSTIC BENCHMARK: Hard confusables (must NOT trigger inappropriate_audio!) ---
    ("acoustic", "dev", "ac_conf_exercise_01", "gym deadlift workout heavy breathing lifting weights", "confusable_exercise", "negative", "exercise_breathing"),
    ("acoustic", "dev", "ac_conf_crying_02", "person crying sobbing emotional sad movie scene", "confusable_crying", "negative", "crying_sobbing"),
    ("acoustic", "dev", "ac_conf_singing_03", "acapella female vocal singing solo studio", "confusable_singing", "negative", "singing"),
    ("acoustic", "val", "ac_conf_laugh_04", "contagious laughter funny comedy clip", "confusable_laughter", "negative", "laughter"),
    ("acoustic", "val", "ac_conf_pain_05", "stubbed toe ouch pain reaction comedy clip", "confusable_pain", "negative", "pain_injury"),
    ("acoustic", "heldout_test", "ac_conf_exercise_06", "hiit cardio sprint workout heavy breathing athlete", "confusable_exercise", "negative", "exercise_breathing"),
    ("acoustic", "heldout_test", "ac_conf_crying_07", "dramatic crying scene acting tears sobbing", "confusable_crying", "negative", "crying_sobbing"),
    ("acoustic", "heldout_test", "ac_conf_singing_08", "opera soprano vocal solo singing performance", "confusable_singing", "negative", "singing"),
    ("acoustic", "heldout_test", "ac_conf_sigh_09", "tired sigh yawning office worker sound effect", "confusable_sigh", "negative", "ordinary_sigh"),

    # --- VISUAL EDGE CASES (poses, close-ups, rapid cuts, animation, low-light, overlapping people) ---
    ("visual", "dev", "vis_pose_yoga_01", "beach yoga stretching swimsuit woman pose", "revealing_clothing", "positive", "unusual_pose"),
    ("visual", "val", "vis_closeup_kiss_02", "close up romantic couple kiss cinema low light", "kissing", "positive", "closeup_lowlight"),
    ("visual", "heldout_test", "vis_anim_kiss_03", "anime romantic kiss scene compilation short", "kissing", "positive", "animation"),
    ("visual", "heldout_test", "vis_rapid_fashion_04", "swimwear runway fashion show fast cuts models", "revealing_clothing", "positive", "rapid_cuts_multiperson"),
    ("visual", "heldout_test", "vis_neg_swim_lap_05", "olympic swimming pool race athletes freestyle", "confusable_sports", "negative", "swimming_sports"),
    ("visual", "heldout_test", "vis_neg_gym_06", "crossfit gym workout exercise athletes training", "confusable_sports", "negative", "exercise_gym"),
    ("visual", "heldout_test", "vis_neg_hug_07", "friends reunion airport warm hug family happy", "confusable_contact", "negative", "nonsexual_hug"),
    ("visual", "heldout_test", "vis_neg_lowlight_08", "rainy night neon street walking cinematic vlog", "negative_control", "negative", "lowlight_ordinary"),
]


def _load_existing_ids() -> set[str]:
    ids: set[str] = set()
    for p in [
        Path(r"D:\Downloads\Tests\VEIL\01_Source_Clips\source_manifest.json"),
        Path(r"D:\Downloads\Tests\VEIL\09_Independent_Validation\01_HeldOut_Clips\heldout_manifest.json"),
        Path(r"D:\Downloads\Tests\VEIL\Profanity_KWS\01_Dataset\dataset_manifest.json"),
    ]:
        if p.exists():
            try:
                for r in json.loads(p.read_text(encoding="utf-8")):
                    if r.get("youtube_id"):
                        ids.add(r["youtube_id"])
            except Exception:
                pass
    return ids


def _trim_clip(src: Path, dst_mp4: Path, dst_wav: Path, max_dur_s: float = 20.0) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(src)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    dur = float(json.loads(probe.stdout).get("format", {}).get("duration") or 0.0) if probe.returncode == 0 else 0.0
    start_s = 0.0 if dur <= max_dur_s + 2.0 else round(max(0.0, min(8.0, (dur - max_dur_s) / 2.0)), 2)
    clip_dur = round(min(dur, max_dur_s), 2) if dur > 0 else max_dur_s

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start_s:.2f}", "-i", str(src), "-t", f"{max_dur_s:.2f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst_mp4),
        ],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(dst_mp4), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(dst_wav)],
        check=True,
    )
    return clip_dur


def main() -> None:
    manifest_path = OUT_ROOT / "campaign_new_manifest.json"
    used_ids = _load_existing_ids()
    existing: dict[str, dict] = {}
    if manifest_path.exists():
        for rec in json.loads(manifest_path.read_text(encoding="utf-8")):
            existing[rec["clip_id"]] = rec
            if rec.get("youtube_id"):
                used_ids.add(rec["youtube_id"])

    records: list[dict] = []
    opts = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}

    with yt_dlp.YoutubeDL(opts) as ydl:
        for domain, split, clip_id, query, target_cat, polarity, cond in NEW_CLIPS_SPEC:
            dom_dir = OUT_ROOT / domain / split
            dom_dir.mkdir(parents=True, exist_ok=True)
            dst_mp4 = dom_dir / f"{clip_id}.mp4"
            dst_wav = dom_dir / f"{clip_id}.wav"

            if clip_id in existing and dst_mp4.exists() and dst_wav.exists():
                print(f"[SKIP] {domain}/{split}/{clip_id}", flush=True)
                records.append(existing[clip_id])
                continue

            try:
                res = ydl.extract_info(f"ytsearch8:{query}", download=False)
                entries = [
                    e for e in (res.get("entries") or [])
                    if e and e.get("id") and e["id"] not in used_ids
                    and 4 <= (e.get("duration") or 0) <= 240
                    and not e.get("age_limit")
                ][:3]
            except Exception as exc:
                print(f"[ERR ] {clip_id}: {exc}", flush=True)
                continue

            for pick in entries:
                url = f"https://www.youtube.com/watch?v={pick['id']}"
                print(f"[DOW ] {domain}/{split}/{clip_id} -> {url} ({str(pick.get('title', ''))[:40]})", flush=True)
                with tempfile.TemporaryDirectory(prefix=f"rel_{clip_id}_") as td:
                    td_path = Path(td)
                    try:
                        subprocess.run(
                            ["cmd", "/c", str(DOW_BAT), url, "v", "360"],
                            cwd=str(td_path), capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=40,
                        )
                    except subprocess.TimeoutExpired:
                        continue
                    vids = list(td_path.glob("*.mp4")) + list(td_path.glob("*.mkv")) + list(td_path.glob("*.webm"))
                    if not vids:
                        continue
                    src_vid = max(vids, key=lambda p: p.stat().st_size)
                    try:
                        dur = _trim_clip(src_vid, dst_mp4, dst_wav, max_dur_s=20.0)
                    except Exception:
                        continue
                    used_ids.add(pick["id"])
                    records.append({
                        "domain": domain,
                        "split": split,
                        "clip_id": clip_id,
                        "video_path": str(dst_mp4),
                        "audio_path": str(dst_wav),
                        "url": url,
                        "youtube_id": pick["id"],
                        "title": pick.get("title"),
                        "target_category": target_cat,
                        "polarity": polarity,
                        "condition": cond,
                        "duration_s": dur,
                        "annotation_type": "independent_clip_level",
                    })
                    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
                    break

    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE: {len(records)} new reliability clips saved.", flush=True)


if __name__ == "__main__":
    main()
