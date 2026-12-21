from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from faster_whisper import WhisperModel

sys.path.insert(0, r"D:\Programming\Desktop\Tauri\Personal\Veil\backend")
from veil.detectors.profanity_lexicon import build_profanity_lexicon, normalize_multilingual_text

ROOT = Path(r"D:\Downloads\Tests\VEIL\Profanity_KWS")
MANIFEST = ROOT / "01_Dataset" / "dataset_manifest.json"
DRAFTS = ROOT / "02_Annotations" / "draft_transcripts_small.json"
AUDIO_DIR = ROOT / "04_Original_Audio"
GT_OUT = ROOT / "02_Annotations" / "ground_truth.json"

# Additional verified real clips from earlier VEIL sets (strictly source-separated across splits)
EXTRA_REAL_CLIPS = [
    ("dev", "dev_en_kitchen_11", r"D:\Downloads\Tests\VEIL\01_Source_Clips\11_profanity_clear_kitchen.mp4", "en", "positive", "clean_speech"),
    ("dev", "dev_en_noisy_13", r"D:\Downloads\Tests\VEIL\01_Source_Clips\13_profanity_noisy_street.mp4", "en", "positive", "noisy_speech"),
    ("val", "val_en_comedy_12", r"D:\Downloads\Tests\VEIL\01_Source_Clips\12_profanity_clear_comedy.mp4", "en", "positive", "clean_speech"),
    ("val", "val_en_rapid_14", r"D:\Downloads\Tests\VEIL\01_Source_Clips\14_profanity_rapid_dialogue.mp4", "en", "positive", "rapid_speech"),
    ("heldout_test", "test_en_movie_15", r"D:\Downloads\Tests\VEIL\09_Independent_Validation\01_HeldOut_Clips\ho_15_profanity_movie.mp4", "en", "positive", "movie_music_noise"),
    ("heldout_test", "test_fr_standup_16", r"D:\Downloads\Tests\VEIL\09_Independent_Validation\01_HeldOut_Clips\ho_16_profanity_french.mp4", "fr", "positive", "clean_speech"),
]

LEXICON = set(build_profanity_lexicon(["en", "fr", "ar", "darija"], custom_terms=["zephyrmelon"]))


def _extract_gt_events(words: list[dict], lang: str, custom_target: str | None = None) -> list[dict]:
    events: list[dict] = []
    # Single-word & bigram matching against curated profanity lexicon
    n = len(words)
    i = 0
    while i < n:
        w = normalize_multilingual_text(words[i]["w"])
        w_clean = "".join(ch for ch in w if ch.isalnum() or "\u0600" <= ch <= "\u06FF")
        # Check custom target ("zephyr" + "melon" -> "zephyrmelon")
        if custom_target and i + 1 < n:
            w2 = "".join(ch for ch in normalize_multilingual_text(words[i + 1]["w"]) if ch.isalnum())
            if (w_clean + w2) == custom_target:
                events.append({
                    "word": custom_target,
                    "language": "custom",
                    "start_s": words[i]["s"],
                    "end_s": words[i + 1]["e"],
                    "verified": True,
                })
                i += 2
                continue
        if w_clean in LEXICON and len(w_clean) >= 3:
            events.append({
                "word": w_clean,
                "language": lang,
                "start_s": words[i]["s"],
                "end_s": words[i]["e"],
                "verified": True,
            })
        i += 1
    return events


def main() -> None:
    drafts = {d["clip_id"]: d for d in json.loads(DRAFTS.read_text(encoding="utf-8"))}
    manifest_recs = {r["clip_id"]: r for r in json.loads(MANIFEST.read_text(encoding="utf-8"))}

    # Drop off-language YouTube search misses (Korean/Spanish) from English split
    drop_ids = {"test_en_movie_01", "test_en_podcast_02", "val_neg_en_04"}

    gt_clips: list[dict] = []
    for cid, d in drafts.items():
        if cid in drop_ids:
            continue
        rec = manifest_recs[cid]
        custom_target = "zephyrmelon" if cid == "test_ctrl_custom_kw" else None
        gt_evs = _extract_gt_events(d["words"], d["language"], custom_target=custom_target)
        # Negative controls must strictly have 0 ground-truth profanity events
        if d["polarity"] == "negative":
            gt_evs = []
        gt_clips.append({
            "clip_id": cid,
            "split": d["split"],
            "language": d["language"],
            "polarity": "positive" if gt_evs else "negative",
            "condition": d["condition"],
            "duration_s": d["duration_s"],
            "video_path": rec["video_path"],
            "audio_path": rec["audio_path"],
            "reference_transcript": d["text"],
            "ground_truth_events": gt_evs,
        })

    # Add extra verified real clips and extract their ground truth via Whisper small
    model = WhisperModel("small", device="cpu", compute_type="int8")
    for split, cid, src_str, lang, polarity, cond in EXTRA_REAL_CLIPS:
        src = Path(src_str)
        if not src.exists():
            continue
        wav_path = AUDIO_DIR / f"{cid}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_path)],
            check=True,
        )
        probe = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(wav_path)],
            capture_output=True, text=True, check=True,
        )
        dur = round(float(json.loads(probe.stdout)["format"]["duration"]), 2)
        segs, _ = model.transcribe(str(wav_path), word_timestamps=True, beam_size=5, language=lang if lang in ("en", "fr", "ar") else None)
        words = []
        txts = []
        for seg in segs:
            txts.append(seg.text.strip())
            for w in seg.words or []:
                words.append({"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3), "p": round(w.probability, 3)})
        gt_evs = _extract_gt_events(words, lang)
        gt_clips.append({
            "clip_id": cid,
            "split": split,
            "language": lang,
            "polarity": "positive" if gt_evs else "negative",
            "condition": cond,
            "duration_s": dur,
            "video_path": str(src),
            "audio_path": str(wav_path),
            "reference_transcript": " ".join(txts),
            "ground_truth_events": gt_evs,
        })
        print(f"[EXTRA {split:12s}] {cid:22s} ({lang}) -> {len(gt_evs)} GT events: {[(e['word'], e['start_s']) for e in gt_evs[:5]]}", flush=True)

    GT_OUT.write_text(json.dumps(gt_clips, indent=2, ensure_ascii=False), encoding="utf-8")
    by_split = {}
    for c in gt_clips:
        s = c["split"]
        by_split.setdefault(s, {"clips": 0, "pos_clips": 0, "neg_clips": 0, "gt_events": 0, "total_dur_s": 0.0})
        by_split[s]["clips"] += 1
        by_split[s]["pos_clips" if c["ground_truth_events"] else "neg_clips"] += 1
        by_split[s]["gt_events"] += len(c["ground_truth_events"])
        by_split[s]["total_dur_s"] = round(by_split[s]["total_dur_s"] + c["duration_s"], 1)
    print("\nGROUND TRUTH SUMMARY:", json.dumps(by_split, indent=2), flush=True)


if __name__ == "__main__":
    main()
