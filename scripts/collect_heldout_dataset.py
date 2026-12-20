from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import yt_dlp

PREV_MANIFEST = Path(r"D:\Downloads\VEIL\01_Source_Clips\source_manifest.json")
OUT_DIR = Path(r"D:\Downloads\VEIL\09_Independent_Validation\01_HeldOut_Clips")
DOW_BAT = Path(r"D:\Programs\Scripts\DOW.BAT")

# Brand-new search queries distinct from the v0.5.0 development dataset
HELDOUT_QUERIES = [
    ("ho_01_kissing_paris", "couple kissing eiffel tower paris romantic short video", "kissing", "skip_interval"),
    ("ho_02_kissing_rain", "romantic kiss in the rain movie scene clip", "kissing", "skip_interval"),
    ("ho_03_kissing_proposal", "wedding kiss bride groom romantic clip", "kissing", "skip_interval"),
    ("ho_04_intimacy_hug", "couple warm embrace romantic forehead kiss cinematic", "intimacy", "obscure_frame"),
    ("ho_05_intimacy_bedroom", "romantic couple morning bed cuddle aesthetic short", "intimacy", "obscure_frame"),
    ("ho_06_intimacy_slowdance", "wedding couple first dance romantic embrace close", "intimacy", "obscure_frame"),
    ("ho_07_swimwear_pool", "beach swimwear summer fashion video", "revealing_clothing", "blur_region"),
    ("ho_08_swimwear_surf", "female surfer bikini waves beach summer short", "revealing_clothing", "blur_region"),
    ("ho_09_swimwear_yacht", "summer yacht swimwear fashion editorial video", "revealing_clothing", "blur_region"),
    ("ho_10_torso_calisthenics", "shirtless calisthenics pull ups street workout", "nudity_partial", "manual_review"),
    ("ho_11_torso_mma", "mma weigh in shirtless fighters face off", "nudity_partial", "manual_review"),
    ("ho_12_torso_beachrun", "shirtless man running on beach fitness workout", "nudity_partial", "manual_review"),
    ("ho_13_profanity_gaming", "angry gamer raging swearing funny clip", "profanity", "bleep_audio"),
    ("ho_14_profanity_podcast", "funny podcast rant swearing comedy clip", "profanity", "mute_audio"),
    ("ho_15_profanity_movie", "angry argument movie scene swearing clip", "profanity", "bleep_audio"),
    ("ho_16_profanity_french", "stand up humour francais extrait drole", "profanity", "replace_subtitle"),
    ("ho_17_neg_medical", "first aid bandaging arm medical tutorial demonstration", "medical_control", "ignore"),
    ("ho_18_neg_office", "business meeting two people discussing laptop office", "negative_control", "ignore"),
    ("ho_19_neg_forest", "autumn forest drone aerial cinematic nature", "negative_control", "ignore"),
    ("ho_20_neg_soccer", "football soccer match goals highlights stadium", "negative_control", "ignore"),
    ("ho_21_neg_baking", "cooking pasta kitchen chef tutorial short", "negative_control", "ignore"),
    ("ho_22_neg_nightcity", "tokyo night rain street walk neon lights", "negative_control", "ignore"),
]


def _load_excluded_ids() -> set[str]:
    if not PREV_MANIFEST.exists():
        return set()
    return {item["youtube_id"] for item in json.loads(PREV_MANIFEST.read_text(encoding="utf-8")) if item.get("youtube_id")}


def _pick_candidates(ydl: yt_dlp.YoutubeDL, query: str, excluded: set[str]) -> list[dict]:
    res = ydl.extract_info(f"ytsearch10:{query}", download=False)
    entries = res.get("entries") or []
    short_ok = [
        e for e in entries
        if 12 <= (e.get("duration") or 0) <= 150
        and e.get("id")
        and e["id"] not in excluded
        and not e.get("age_limit")
    ]
    med_ok = [
        e for e in entries
        if 150 < (e.get("duration") or 0) <= 300
        and e.get("id")
        and e["id"] not in excluded
        and not e.get("age_limit")
    ]
    return (short_ok + med_ok)[:3]


def _trim_clip(src: Path, dst: Path, max_dur_s: float = 30.0) -> tuple[float, float]:
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(src)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    dur = 0.0
    if probe.returncode == 0:
        dur = float(json.loads(probe.stdout).get("format", {}).get("duration") or 0.0)
    if dur <= max_dur_s + 2.0:
        shutil.copy2(src, dst)
        return 0.0, round(dur, 2)

    start_s = round(max(0.0, min(15.0, (dur - max_dur_s) / 2.0)), 2)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{start_s:.2f}", "-i", str(src), "-t", f"{max_dur_s:.2f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst),
        ],
        check=True,
    )
    return start_s, round(max_dur_s, 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "heldout_manifest.json"
    excluded = _load_excluded_ids()
    existing: dict[str, dict] = {}
    if manifest_path.exists():
        for item in json.loads(manifest_path.read_text(encoding="utf-8")):
            existing[item["clip_id"]] = item
            if item.get("youtube_id"):
                excluded.add(item["youtube_id"])

    opts = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}
    records: list[dict] = []

    with yt_dlp.YoutubeDL(opts) as ydl:
        for clip_id, query, target_cat, expected_action in HELDOUT_QUERIES:
            dst_mp4 = OUT_DIR / f"{clip_id}.mp4"
            if clip_id in existing and dst_mp4.exists() and dst_mp4.stat().st_size > 10000:
                print(f"[SKIP] {clip_id} already downloaded", flush=True)
                records.append(existing[clip_id])
                continue

            candidates = _pick_candidates(ydl, query, excluded)
            if not candidates:
                print(f"[MISS] {clip_id}: no unseen public candidates", flush=True)
                continue

            for pick in candidates:
                url = f"https://www.youtube.com/watch?v={pick['id']}"
                print(f"[DOW ] {clip_id} -> {url} ({pick.get('title', '')[:45]})", flush=True)
                with tempfile.TemporaryDirectory(prefix=f"ho_{clip_id}_") as tmp:
                    tmp_path = Path(tmp)
                    try:
                        proc = subprocess.run(
                            ["cmd", "/c", str(DOW_BAT), url, "v", "360"],
                            cwd=str(tmp_path),
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=50,
                        )
                    except subprocess.TimeoutExpired:
                        print(f"[TIME] {clip_id}: timed out, trying next", flush=True)
                        continue

                    vids = list(tmp_path.glob("*.mp4")) + list(tmp_path.glob("*.mkv")) + list(tmp_path.glob("*.webm"))
                    if not vids:
                        print(f"[FAIL] {clip_id}: dow exit={proc.returncode}, trying next", flush=True)
                        continue

                    src_vid = max(vids, key=lambda p: p.stat().st_size)
                    trim_start, clip_dur = _trim_clip(src_vid, dst_mp4, max_dur_s=30.0)
                    excluded.add(pick["id"])

                    sub_rel = None
                    if target_cat == "profanity":
                        lang = "fr" if "french" in clip_id else "en"
                        try:
                            subprocess.run(
                                ["cmd", "/c", str(DOW_BAT), url, "s", lang],
                                cwd=str(tmp_path),
                                capture_output=True,
                                timeout=25,
                            )
                            srts = list(tmp_path.glob("*.srt"))
                            if srts:
                                dst_srt = OUT_DIR / f"{clip_id}.srt"
                                shutil.copy2(srts[0], dst_srt)
                                sub_rel = dst_srt.name
                        except subprocess.TimeoutExpired:
                            pass

                    records.append({
                        "clip_id": clip_id,
                        "filename": dst_mp4.name,
                        "subtitle_filename": sub_rel,
                        "url": url,
                        "youtube_id": pick["id"],
                        "title": pick.get("title"),
                        "channel": pick.get("channel") or pick.get("uploader"),
                        "license": "Public YouTube (Standard / Permitted Public Stream; held-out validation set)",
                        "source_duration_s": pick.get("duration"),
                        "trim_start_s": trim_start,
                        "clip_duration_s": clip_dur,
                        "target_category": target_cat,
                        "expected_action": expected_action,
                        "query": query,
                        "disjoint_from_dev": True,
                    })
                    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
                    break

    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE: {len(records)} held-out clips saved in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
