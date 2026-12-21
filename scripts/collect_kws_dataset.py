from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import yt_dlp

DOW_BAT = Path(r"D:\Programs\Scripts\DOW.BAT")
OUT_ROOT = Path(r"D:\Downloads\Tests\VEIL\Profanity_KWS\01_Dataset")

# Source-separated dev / val / heldout_test real-world multilingual clips
# Covering: EN, FR, MSA Arabic, Algerian Darija, code-switching, movie/music/noise,
# clean negatives, confusable innocent speech, rapid speech, no-subtitle clips.
DATASET_SPEC = [
    # --- DEV SPLIT (used for threshold calibration & ablations) ---
    ("dev", "dev_en_clean_01", "gordon ramsay angry kitchen swearing funny clip", "en", "positive", "clean_speech"),
    ("dev", "dev_en_movie_02", "angry movie argument scene swearing clip", "en", "positive", "movie_music_noise"),
    ("dev", "dev_fr_comedy_03", "sketch humour francais gros mots drole", "fr", "positive", "clean_speech"),
    ("dev", "dev_ar_angry_04", "مشهد غضب مصري مضحك سب شتائم فيلم", "ar", "positive", "movie_music_noise"),
    ("dev", "dev_dz_darija_05", "الجزائر غضب الشارع دارجة جزائرية مضحك", "darija", "positive", "noisy_speech"),
    ("dev", "dev_neg_en_06", "english pronunciation duck luck truck sheet shift beach pitch", "en", "negative", "confusable_innocent"),
    ("dev", "dev_neg_fr_07", "apprendre le francais dialogue simple bonjour merci cafe", "fr", "negative", "clean_negative"),
    ("dev", "dev_neg_ar_08", "نشرة اخبار عربية فصحى قصيرة", "ar", "negative", "clean_negative"),

    # --- VAL SPLIT (used for hyperparameter & model selection) ---
    ("val", "val_en_rapid_01", "funny gaming rage rapid swearing clip", "en", "positive", "rapid_speech"),
    ("val", "val_fr_rant_02", "coup de gueule francais drole putain merde", "fr", "positive", "noisy_speech"),
    ("val", "val_dz_code_03", "podcast algerien darija francais discussion drole", "darija", "positive", "code_switching"),
    ("val", "val_neg_en_04", "cooking pasta tutorial chef kitchen clean speech", "en", "negative", "clean_negative"),
    ("val", "val_neg_dz_05", "وصفة طبخ جزائرية دارجة قهوة وخبز", "darija", "negative", "confusable_innocent"),

    # --- HELD-OUT TEST SPLIT (strictly unseen during tuning; final tournament reporting) ---
    ("heldout_test", "test_en_movie_01", "funny movie rant swearing comedy scene", "en", "positive", "movie_music_noise"),
    ("heldout_test", "test_en_podcast_02", "comedy podcast funny rant swearing clip", "en", "positive", "noisy_speech"),
    ("heldout_test", "test_fr_movie_03", "extrait film francais dispute drole putain", "fr", "positive", "movie_music_noise"),
    ("heldout_test", "test_ar_scene_04", "مشهد فيلم عربي عصبية وشتيمة", "ar", "positive", "movie_music_noise"),
    ("heldout_test", "test_dz_darija_05", "فيديو مضحك بالدارجة الجزائرية عصبية", "darija", "positive", "code_switching"),
    ("heldout_test", "test_neg_confusable_06", "english minimal pairs beach bitch sheet shit duck fuck pronunciation", "en", "negative", "confusable_innocent"),
    ("heldout_test", "test_neg_office_07", "business meeting conversation office clean dialogue", "en", "negative", "clean_negative"),
    ("heldout_test", "test_neg_fr_08", "documentaire nature france narration calme", "fr", "negative", "clean_negative"),
    ("heldout_test", "test_neg_ar_09", "وثائقي قصير باللغة العربية الفصحى عن الطبيعة", "ar", "negative", "clean_negative"),
]


def _trim_to_wav_and_mp4(src: Path, dst_mp4: Path, dst_wav: Path, max_dur_s: float = 25.0) -> tuple[float, float]:
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(src)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    dur = 0.0
    if probe.returncode == 0:
        dur = float(json.loads(probe.stdout).get("format", {}).get("duration") or 0.0)
    start_s = 0.0 if dur <= max_dur_s + 2.0 else round(max(0.0, min(12.0, (dur - max_dur_s) / 2.0)), 2)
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
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(dst_mp4), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(dst_wav),
        ],
        check=True,
    )
    return start_s, clip_dur


def main() -> None:
    manifest_path = OUT_ROOT / "dataset_manifest.json"
    existing: dict[str, dict] = {}
    used_yt_ids: set[str] = set()
    if manifest_path.exists():
        for rec in json.loads(manifest_path.read_text(encoding="utf-8")):
            existing[rec["clip_id"]] = rec
            if rec.get("youtube_id"):
                used_yt_ids.add(rec["youtube_id"])

    records: list[dict] = []
    opts = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}

    with yt_dlp.YoutubeDL(opts) as ydl:
        for split, clip_id, query, lang, polarity, condition in DATASET_SPEC:
            split_dir = OUT_ROOT / split
            split_dir.mkdir(parents=True, exist_ok=True)
            dst_mp4 = split_dir / f"{clip_id}.mp4"
            dst_wav = Path(r"D:\Downloads\Tests\VEIL\Profanity_KWS\04_Original_Audio") / f"{clip_id}.wav"
            dst_wav.parent.mkdir(parents=True, exist_ok=True)

            if clip_id in existing and dst_mp4.exists() and dst_wav.exists():
                print(f"[SKIP] {split}/{clip_id}", flush=True)
                records.append(existing[clip_id])
                continue

            try:
                res = ydl.extract_info(f"ytsearch8:{query}", download=False)
                entries = [
                    e for e in (res.get("entries") or [])
                    if e and e.get("id") and e["id"] not in used_yt_ids
                    and 8 <= (e.get("duration") or 0) <= 240
                    and not e.get("age_limit")
                ][:3]
            except Exception as exc:
                print(f"[ERR ] {clip_id} search failed: {exc}", flush=True)
                continue

            for pick in entries:
                url = f"https://www.youtube.com/watch?v={pick['id']}"
                print(f"[DOW ] {split}/{clip_id} -> {url} ({str(pick.get('title', ''))[:42]})", flush=True)
                with tempfile.TemporaryDirectory(prefix=f"kws_{clip_id}_") as td:
                    td_path = Path(td)
                    try:
                        proc = subprocess.run(
                            ["cmd", "/c", str(DOW_BAT), url, "v", "360"],
                            cwd=str(td_path), capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=45,
                        )
                    except subprocess.TimeoutExpired:
                        continue
                    vids = list(td_path.glob("*.mp4")) + list(td_path.glob("*.mkv")) + list(td_path.glob("*.webm"))
                    if not vids:
                        continue
                    src_vid = max(vids, key=lambda p: p.stat().st_size)
                    try:
                        t_start, clip_dur = _trim_to_wav_and_mp4(src_vid, dst_mp4, dst_wav, max_dur_s=25.0)
                    except Exception:
                        continue
                    used_yt_ids.add(pick["id"])
                    records.append({
                        "split": split,
                        "clip_id": clip_id,
                        "video_path": str(dst_mp4),
                        "audio_path": str(dst_wav),
                        "url": url,
                        "youtube_id": pick["id"],
                        "title": pick.get("title"),
                        "channel": pick.get("channel") or pick.get("uploader"),
                        "language": lang,
                        "polarity": polarity,
                        "condition": condition,
                        "trim_start_s": t_start,
                        "duration_s": clip_dur,
                        "has_subtitles": False,
                    })
                    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
                    break

    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDONE: {len(records)} multilingual KWS clips saved in {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
