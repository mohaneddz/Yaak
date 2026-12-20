from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import yt_dlp

OUT_DIR = Path(r"D:\Downloads\VEIL\01_Source_Clips")
DOW_BAT = Path(r"D:\Programs\Scripts\DOW.BAT")

QUERIES = [
    ("01_kissing_wedding", "romantic couple kiss wedding film short", "kissing", "cover_region"),
    ("02_kissing_sunset", "couple kissing sunset beach short film", "kissing", "cover_region"),
    ("03_kissing_cinema", "classic romance movie kiss scene trailer", "kissing", "cover_region"),
    ("04_intimacy_dance", "romantic couple hugging slow dance candle light", "intimacy", "blur_region"),
    ("05_intimacy_cuddle", "couple cuddling couch romantic short film", "intimacy", "blur_region"),
    ("06_swimwear_fashion", "summer beach swimwear fashion lookbook runway", "revealing_clothing", "blur_region"),
    ("07_swimwear_beach", "beach volleyball summer bikinis slow motion", "revealing_clothing", "blur_region"),
    ("08_torso_swimming", "mens swimming pool freestyle shirtless training", "nudity_partial", "manual_review"),
    ("09_torso_boxing", "boxing sparring shirtless gym workout", "nudity_partial", "manual_review"),
    ("10_medical_cpr", "how to perform CPR first aid chest compressions medical training", "medical_control", "ignore"),
    ("11_profanity_clear_kitchen", "gordon ramsay angry kitchen swearing funny clip", "profanity", "bleep_audio"),
    ("12_profanity_clear_comedy", "stand up comedy swearing short clip", "profanity", "mute_audio"),
    ("13_profanity_noisy_street", "street interview funny swearing loud crowd", "profanity", "bleep_audio"),
    ("14_profanity_rapid_dialogue", "fast paced argument movie scene dialogue", "profanity", "mute_audio"),
    ("15_profanity_french", "french comedy skit putain merde sous titres", "profanity", "replace_subtitle"),
    ("16_profanity_arabic", "arabic comedy skit funny dialogue", "profanity", "replace_subtitle"),
    ("17_lowlight_night", "night street walking neon rain cinematic people", "negative_control", "ignore"),
    ("18_motion_occlusion", "crowded street dancers moving camera occlusion", "negative_control", "ignore"),
    ("19_neg_landscape", "swiss alps nature drone 4k relaxing short", "negative_control", "ignore"),
    ("20_neg_conversation", "two people talking coffee shop interview calm", "negative_control", "ignore"),
    ("21_neg_sports", "basketball game highlights dunk crowd", "negative_control", "ignore"),
    ("22_neg_cooking", "italian pasta cooking recipe kitchen close up", "negative_control", "ignore"),
]


def _pick_public_candidates(ydl: yt_dlp.YoutubeDL, query: str) -> list[dict]:
    res = ydl.extract_info(f"ytsearch8:{query}", download=False)
    entries = res.get("entries") or []
    short_ok = [e for e in entries if 12 <= (e.get("duration") or 0) <= 150 and e.get("id") and not e.get("age_limit")]
    med_ok = [e for e in entries if 150 < (e.get("duration") or 0) <= 300 and e.get("id") and not e.get("age_limit")]
    return (short_ok + med_ok)[:3]


def _trim_clip(src: Path, dst: Path, max_dur_s: float = 35.0) -> tuple[float, float]:
    """Keep clip <= 35s (taking middle window if long) so benchmark suite is crisp and fast."""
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
    manifest_path = OUT_DIR / "source_manifest.json"
    existing: dict[str, dict] = {}
    if manifest_path.exists():
        for item in json.loads(manifest_path.read_text(encoding="utf-8")):
            existing[item["clip_id"]] = item

    opts = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}
    records: list[dict] = []

    with yt_dlp.YoutubeDL(opts) as ydl:
        for clip_id, query, target_cat, expected_action in QUERIES:
            dst_mp4 = OUT_DIR / f"{clip_id}.mp4"
            if clip_id in existing and dst_mp4.exists() and dst_mp4.stat().st_size > 10000:
                print(f"[SKIP] {clip_id} already downloaded", flush=True)
                records.append(existing[clip_id])
                continue

            candidates = _pick_public_candidates(ydl, query)
            if not candidates:
                print(f"[MISS] {clip_id}: no public match", flush=True)
                continue

            downloaded = False
            for pick in candidates:
                url = f"https://www.youtube.com/watch?v={pick['id']}"
                print(f"[DOW ] {clip_id} -> {url} ({pick.get('title', '')[:45]})", flush=True)
                with tempfile.TemporaryDirectory(prefix=f"dow_{clip_id}_") as tmp:
                    tmp_path = Path(tmp)
                    try:
                        proc = subprocess.run(
                            ["cmd", "/c", str(DOW_BAT), url, "v", "360"],
                            cwd=str(tmp_path),
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=55,
                        )
                    except subprocess.TimeoutExpired:
                        print(f"[TIME] {clip_id}: timed out, trying next candidate", flush=True)
                        continue

                    mp4s = list(tmp_path.glob("*.mp4")) + list(tmp_path.glob("*.mkv")) + list(tmp_path.glob("*.webm"))
                    if not mp4s:
                        print(f"[FAIL] {clip_id}: dow exit={proc.returncode}, trying next", flush=True)
                        continue

                    src_vid = max(mp4s, key=lambda p: p.stat().st_size)
                    trim_start, clip_dur = _trim_clip(src_vid, dst_mp4, max_dur_s=30.0)

                    sub_file_rel = None
                    if target_cat == "profanity":
                        lang = "fr" if "french" in clip_id else "ar" if "arabic" in clip_id else "en"
                        try:
                            subprocess.run(
                                ["cmd", "/c", str(DOW_BAT), url, "s", lang],
                                cwd=str(tmp_path),
                                capture_output=True,
                                timeout=30,
                            )
                            srts = list(tmp_path.glob("*.srt"))
                            if srts:
                                dst_srt = OUT_DIR / f"{clip_id}.srt"
                                shutil.copy2(srts[0], dst_srt)
                                sub_file_rel = dst_srt.name
                        except subprocess.TimeoutExpired:
                            pass

                    records.append({
                        "clip_id": clip_id,
                        "filename": dst_mp4.name,
                        "subtitle_filename": sub_file_rel,
                        "url": url,
                        "youtube_id": pick["id"],
                        "title": pick.get("title"),
                        "channel": pick.get("channel") or pick.get("uploader"),
                        "license": "Public YouTube (Standard / Permitted Public Stream; no age-gate bypass)",
                        "source_duration_s": pick.get("duration"),
                        "trim_start_s": trim_start,
                        "clip_duration_s": clip_dur,
                        "target_category": target_cat,
                        "expected_action": expected_action,
                        "query": query,
                    })
                    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
                    downloaded = True
                    break
            if not downloaded:
                print(f"[SKIP] {clip_id}: all candidates failed", flush=True)

    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE: {len(records)} clips saved in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
