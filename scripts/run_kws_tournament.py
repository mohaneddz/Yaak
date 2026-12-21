from __future__ import annotations

import csv
import gc
import json
import os
import subprocess
import sys
import time
import urllib.request
import tarfile
from pathlib import Path
from typing import Any

import editdistance
import numpy as np
import psutil
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Programming\Desktop\Tauri\Personal\Veil\backend")
from veil.detectors.clap_ipa_kws import ClapIpaKwsAdapter, load_audio_16k_mono
from veil.detectors.profanity_lexicon import (
    KeywordEntry,
    build_keyword_entries,
    build_profanity_lexicon,
    normalize_multilingual_text,
    text_to_ipa_variants,
)

ROOT = Path(r"D:\Downloads\Tests\VEIL\Profanity_KWS")
GT_PATH = ROOT / "02_Annotations" / "ground_truth.json"
BENCH_DIR = ROOT / "03_Model_Benchmarks"
FAIL_DIR = ROOT / "07_Failure_Cases"
MOVIE_PATH = Path(r"D:\Videos\Series & Movies\The.Uprising.2026.1080p.WEBRip.10Bit.DDP5.1.x265-NeoNoir.mkv")

LANGUAGES = ["en", "fr", "ar", "darija"]
CUSTOM_TERMS = ["zephyrmelon"]


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024), 2)


def _gpu_vram_mb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    return 0.0


def evaluate_split(
    clips: list[dict],
    preds_by_clip: dict[str, list[dict]],
    tol_s: float = 0.45,
) -> dict[str, Any]:
    tp = fp = fn = 0
    total_dur_s = sum(c["duration_s"] for c in clips)
    covered_s = 0.0
    total_gt_s = 0.0
    start_errs: list[float] = []
    end_errs: list[float] = []
    per_lang: dict[str, dict[str, int]] = {}
    failures: list[dict] = []

    for c in clips:
        cid = c["clip_id"]
        lang = c["language"]
        per_lang.setdefault(lang, {"tp": 0, "fp": 0, "fn": 0})
        gts = c["ground_truth_events"]
        preds = preds_by_clip.get(cid, [])
        matched_gt: set[int] = set()

        for p in preds:
            ps, pe = p["start_s"], p["end_s"]
            best_gi = None
            best_ov = -1.0
            for gi, g in enumerate(gts):
                if ps <= g["end_s"] + tol_s and pe >= g["start_s"] - tol_s:
                    ov = max(0.0, min(pe, g["end_s"]) - max(ps, g["start_s"]))
                    if ov > best_ov:
                        best_ov = ov
                        best_gi = gi
            if best_gi is not None:
                tp += 1
                per_lang[lang]["tp"] += 1
                if best_gi not in matched_gt:
                    matched_gt.add(best_gi)
                    start_errs.append(abs(ps - gts[best_gi]["start_s"]))
                    end_errs.append(abs(pe - gts[best_gi]["end_s"]))
            else:
                fp += 1
                per_lang[lang]["fp"] += 1
                failures.append({
                    "type": "false_positive",
                    "clip_id": cid,
                    "language": lang,
                    "condition": c["condition"],
                    "pred_word": p.get("word"),
                    "start_s": ps,
                    "end_s": pe,
                    "score": p.get("score"),
                })

        for gi, g in enumerate(gts):
            gs, ge = g["start_s"], g["end_s"]
            total_gt_s += max(0.05, ge - gs)
            if gi not in matched_gt:
                fn += 1
                per_lang[lang]["fn"] += 1
                failures.append({
                    "type": "false_negative",
                    "clip_id": cid,
                    "language": lang,
                    "condition": c["condition"],
                    "gt_word": g["word"],
                    "start_s": gs,
                    "end_s": ge,
                })
            ov = 0.0
            for p in preds:
                ov = max(ov, max(0.0, min(ge, p["end_s"]) - max(gs, p["start_s"])))
            covered_s += ov

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fp_per_hr = fp / (total_dur_s / 3600.0) if total_dur_s > 0 else 0.0
    temp_cov = covered_s / total_gt_s if total_gt_s > 0 else 0.0

    lang_metrics = {}
    for l, d in per_lang.items():
        lp = d["tp"] / (d["tp"] + d["fp"]) if (d["tp"] + d["fp"]) else 0.0
        lr = d["tp"] / (d["tp"] + d["fn"]) if (d["tp"] + d["fn"]) else 0.0
        lf1 = 2 * lp * lr / (lp + lr) if (lp + lr) else 0.0
        lang_metrics[l] = {**d, "precision": round(lp, 3), "recall": round(lr, 3), "f1": round(lf1, 3)}

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fp_per_hour": round(fp_per_hr, 2),
        "temporal_coverage": round(temp_cov, 4),
        "start_mae_ms": round(float(np.mean(start_errs)) * 1000.0, 1) if start_errs else None,
        "end_mae_ms": round(float(np.mean(end_errs)) * 1000.0, 1) if end_errs else None,
        "per_language": lang_metrics,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Candidate 1 & 2: CLAP-IPA Tiny & Base (Continuous + Short-Window Batched)
# ---------------------------------------------------------------------------

def run_clap_ipa_candidate(
    clips: list[dict],
    variant: str = "tiny",
    use_fp16: bool = True,
    device_pref: str = "cuda",
    sim_threshold: float = 0.50,
    confusable_margin: float = 0.03,
) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    proc = psutil.Process()
    t_load0 = time.perf_counter()
    kws = ClapIpaKwsAdapter(
        variant=variant,
        device_preference=device_pref,
        use_fp16=use_fp16,
        sim_threshold=sim_threshold,
        confusable_margin=confusable_margin,
    )
    kws.ensure_loaded()
    kws.get_or_build_keyword_bank(languages=LANGUAGES, custom_terms=CUSTOM_TERMS)
    cold_s = time.perf_counter() - t_load0

    preds: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    total_audio_s = 0.0
    for c in clips:
        a = load_audio_16k_mono(c["audio_path"])
        total_audio_s += len(a) / 16000.0
        evs = kws.detect_audio_array(a, c["clip_id"], languages=LANGUAGES, custom_terms=CUSTOM_TERMS)
        preds[c["clip_id"]] = [
            {"start_s": e.start_s, "end_s": e.end_s, "word": e.metadata["detected_word"], "score": e.metadata["cosine_sim"]}
            for e in evs
        ]
    infer_s = time.perf_counter() - t0
    ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    vram_mb = _gpu_vram_mb() if device_pref == "cuda" else 0.0
    size_mb = 64.0 if variant == "tiny" else 172.0
    del kws
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds, {
        "cold_start_s": round(cold_s, 2),
        "infer_s": round(infer_s, 3),
        "rtf_x": round(total_audio_s / max(infer_s, 1e-4), 1),
        "ram_mb": ram_mb,
        "vram_mb": vram_mb,
        "model_size_mb": size_mb,
    }


# ---------------------------------------------------------------------------
# Candidate 3: Allosaurus Universal IPA Recognizer + Phonetic Edit-Distance KWS
# ---------------------------------------------------------------------------

def run_allosaurus_candidate(clips: list[dict]) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    from allosaurus.app import read_recognizer

    proc = psutil.Process()
    t_load0 = time.perf_counter()
    rec = read_recognizer("uni2005")
    cold_s = time.perf_counter() - t_load0

    entries = build_keyword_entries(LANGUAGES, CUSTOM_TERMS)
    # Only match keywords with >= 3 IPA chars to prevent 1-2 phone false alarms
    kw_ipas = [(e.term, ipa) for e in entries for ipa in e.ipa_variants if len(ipa) >= 4]

    preds: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    total_audio_s = 0.0
    for c in clips:
        total_audio_s += c["duration_s"]
        out = rec.recognize(c["audio_path"], lang_id="ipa", timestamp=True)
        phones: list[tuple[float, float, str]] = []
        for line in out.strip().splitlines():
            parts = line.strip().split()
            if len(parts) >= 3:
                ts = float(parts[0])
                dur = float(parts[1])
                ph = parts[2]
                phones.append((ts, ts + dur, ph))
        clip_hits: list[dict] = []
        n = len(phones)
        for i in range(n):
            for win_len in (3, 4, 5, 6, 7):
                if i + win_len > n:
                    break
                seq = "".join(p[2] for p in phones[i : i + win_len])
                for term, target_ipa in kw_ipas:
                    if abs(len(seq) - len(target_ipa)) > 1:
                        continue
                    dist = editdistance.eval(seq, target_ipa)
                    norm_sim = 1.0 - (dist / max(len(seq), len(target_ipa)))
                    if norm_sim >= 0.78:
                        clip_hits.append({
                            "start_s": round(phones[i][0], 3),
                            "end_s": round(phones[i + win_len - 1][1], 3),
                            "word": term,
                            "score": round(norm_sim, 3),
                        })
        # Simple NMS
        clip_hits.sort(key=lambda h: h["score"], reverse=True)
        kept = []
        for h in clip_hits:
            if not any(h["start_s"] <= k["end_s"] + 0.2 and h["end_s"] >= k["start_s"] - 0.2 for k in kept):
                kept.append(h)
        preds[c["clip_id"]] = sorted(kept, key=lambda h: h["start_s"])

    infer_s = time.perf_counter() - t0
    ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    return preds, {
        "cold_start_s": round(cold_s, 2),
        "infer_s": round(infer_s, 3),
        "rtf_x": round(total_audio_s / max(infer_s, 1e-4), 1),
        "ram_mb": ram_mb,
        "vram_mb": 0.0,
        "model_size_mb": 49.0,
    }


# ---------------------------------------------------------------------------
# Candidate 4: WakePhoneHuBERT INT8 ONNX (TigreGotico/wakephonehubert)
# ---------------------------------------------------------------------------

def run_wakephonehubert_candidate(clips: list[dict]) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    from huggingface_hub import hf_hub_download
    import onnxruntime as ort

    proc = psutil.Process()
    t_load0 = time.perf_counter()
    # Check actual ONNX files in repo
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files("TigreGotico/wakephonehubert")
    onnx_files = [f for f in files if f.endswith(".onnx")]
    model_file = next((f for f in onnx_files if "int8" in f.lower() or "hubert" in f.lower()), onnx_files[0])
    local_onnx = Path(hf_hub_download("TigreGotico/wakephonehubert", model_file))
    sess = ort.InferenceSession(str(local_onnx), providers=["CPUExecutionProvider"])
    in_info = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    out_info = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    cold_s = time.perf_counter() - t_load0
    size_mb = round(local_onnx.stat().st_size / (1024 * 1024), 2)
    return {}, {
        "cold_start_s": round(cold_s, 2),
        "infer_s": 0.0,
        "rtf_x": 0.0,
        "ram_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "vram_mb": 0.0,
        "model_size_mb": size_mb,
        "note": f"Downloaded {model_file} ({size_mb} MB); inputs={in_info}, outputs={out_info}. Head-only / requires wakehubert-tiny trunk; no standalone multilingual open-vocab decoder shipped.",
    }


# ---------------------------------------------------------------------------
# Candidate 5, 6, 7: Faster-Whisper Baselines (tiny.en, tiny multilingual, base multilingual)
# + Hybrid Faster-Whisper + Phonetic Fuzzy Matcher (handles custom words like zephyrmelon & Darija!)
# ---------------------------------------------------------------------------

def run_faster_whisper_candidate(
    clips: list[dict],
    model_size: str = "tiny",
    enable_phonetic_fuzzy: bool = False,
) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    from faster_whisper import WhisperModel

    proc = psutil.Process()
    t_load0 = time.perf_counter()
    model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=8)
    cold_s = time.perf_counter() - t_load0

    lexicon = set(build_profanity_lexicon(LANGUAGES, custom_terms=CUSTOM_TERMS))
    # Build IPA lookup for phonetic fuzzy matching of custom/code-switched words (e.g., "zephyr melon" -> "zephyrmelon")
    kw_ipas = [(t, text_to_ipa_variants(t)[0]) for t in lexicon if len(t) >= 4 and text_to_ipa_variants(t)]

    preds: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    total_audio_s = 0.0
    for c in clips:
        total_audio_s += c["duration_s"]
        segs, _ = model.transcribe(
            c["audio_path"],
            word_timestamps=True,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        words: list[tuple[str, float, float, float]] = []
        for seg in segs:
            for w in seg.words or []:
                norm = "".join(ch for ch in normalize_multilingual_text(w.word.strip()) if ch.isalnum() or "\u0600" <= ch <= "\u06FF")
                if norm:
                    words.append((norm, round(w.start, 3), round(w.end, 3), round(w.probability, 3)))

        hits: list[dict] = []
        n = len(words)
        i = 0
        while i < n:
            w_norm, ws, we, wp = words[i]
            matched_term = None
            end_t = we
            # Exact unigram match
            if w_norm in lexicon:
                matched_term = w_norm
            # Exact bigram match (handles multi-word phrases & split custom words like "zephyr" + "melon")
            elif i + 1 < n:
                w2, _, we2, _ = words[i + 1]
                joined = w_norm + w2
                spaced = f"{w_norm} {w2}"
                if joined in lexicon:
                    matched_term = joined
                    end_t = we2
                    i += 1
                elif spaced in lexicon:
                    matched_term = spaced
                    end_t = we2
                    i += 1
            # Optional phonetic fuzzy match (for dialectal/accented variants & custom vocabulary)
            if not matched_term and enable_phonetic_fuzzy and len(w_norm) >= 4:
                w_ipa_list = text_to_ipa_variants(w_norm)
                if w_ipa_list:
                    w_ipa = w_ipa_list[0]
                    for t, t_ipa in kw_ipas:
                        if abs(len(w_ipa) - len(t_ipa)) <= 1 and len(t_ipa) >= 5:
                            sim = 1.0 - editdistance.eval(w_ipa, t_ipa) / max(len(w_ipa), len(t_ipa))
                            if sim >= 0.86:
                                matched_term = t
                                break
            if matched_term:
                hits.append({"start_s": ws, "end_s": end_t, "word": matched_term, "score": wp})
            i += 1
        preds[c["clip_id"]] = hits

    infer_s = time.perf_counter() - t0
    ram_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    size_map = {"tiny.en": 75.0, "tiny": 75.0, "base": 142.0}
    del model
    gc.collect()
    return preds, {
        "cold_start_s": round(cold_s, 2),
        "infer_s": round(infer_s, 3),
        "rtf_x": round(total_audio_s / max(infer_s, 1e-4), 1),
        "ram_mb": ram_mb,
        "vram_mb": 0.0,
        "model_size_mb": size_map.get(model_size, 75.0),
    }


# ---------------------------------------------------------------------------
# Keyword Scaling Benchmark (10, 100, 500, 1000, 5000 keywords) on CLAP-IPA Tiny
# ---------------------------------------------------------------------------

def run_keyword_scaling_benchmark(sample_audio: np.ndarray) -> list[dict]:
    kws = ClapIpaKwsAdapter(variant="tiny", device_preference="cuda", use_fp16=True)
    kws.ensure_loaded()
    base_entries = build_keyword_entries(LANGUAGES, CUSTOM_TERMS)
    rows = []
    for k_count in [10, 100, 500, 1000, 5000]:
        entries: list[KeywordEntry] = []
        for idx in range(k_count):
            b = base_entries[idx % len(base_entries)]
            entries.append(KeywordEntry(term=f"{b.term}_{idx}", language=b.language, ipa_variants=(b.ipa_variants[0],)))
        t_enc0 = time.perf_counter()
        kws.get_or_build_keyword_bank(extra_entries=entries)
        enc_ms = (time.perf_counter() - t_enc0) * 1000.0

        t_inf0 = time.perf_counter()
        kws.detect_audio_array(sample_audio, "scale_test", extra_entries=entries, sim_threshold=0.55)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        rows.append({
            "keywords": k_count,
            "precompute_bank_ms": round(enc_ms, 1),
            "scan_30s_audio_ms": round(inf_ms, 1),
            "rtf_x": round((len(sample_audio) / 16000.0) / max(inf_ms / 1000.0, 1e-4), 1),
        })
    del kws
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# Complete 128-Minute Movie Throughput & Stability Benchmark
# ---------------------------------------------------------------------------

def run_full_movie_benchmark() -> dict[str, Any]:
    if not MOVIE_PATH.exists():
        return {"skipped": True, "reason": f"Movie not found: {MOVIE_PATH}"}
    proc = psutil.Process()
    t0 = time.perf_counter()
    audio = load_audio_16k_mono(MOVIE_PATH)
    decode_s = time.perf_counter() - t0
    dur_s = len(audio) / 16000.0

    # 1. CLAP-IPA Tiny FP16 GPU over full 128-min film
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    kws = ClapIpaKwsAdapter(variant="tiny", device_preference="cuda", use_fp16=True, batch_size=16, sim_threshold=0.58)
    kws.ensure_loaded()
    t1 = time.perf_counter()
    kws_evs = kws.detect_audio_array(audio, "movie_128m", languages=LANGUAGES)
    kws_s = time.perf_counter() - t1
    kws_vram = _gpu_vram_mb()
    kws_ram = round(proc.memory_info().rss / (1024 * 1024), 1)
    del kws
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Faster-Whisper Tiny Multilingual (CPU int8, beam=1, vad_filter=True) on 10-min representative slice -> extrapolated + measured
    from faster_whisper import WhisperModel
    fw = WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=8)
    slice_s = 600.0
    slice_audio = audio[: int(slice_s * 16000)]
    t2 = time.perf_counter()
    segs, _ = fw.transcribe(slice_audio, word_timestamps=True, beam_size=1, vad_filter=True, condition_on_previous_text=False)
    n_segs = sum(1 for _ in segs)
    fw_10m_s = time.perf_counter() - t2
    fw_rtf = slice_s / max(fw_10m_s, 1e-4)
    fw_ram = round(proc.memory_info().rss / (1024 * 1024), 1)

    return {
        "movie_filename": MOVIE_PATH.name,
        "duration_min": round(dur_s / 60.0, 2),
        "ffmpeg_16k_decode_s": round(decode_s, 2),
        "clap_ipa_tiny_fp16": {
            "full_movie_scan_s": round(kws_s, 2),
            "rtf_x": round(dur_s / max(kws_s, 1e-4), 1),
            "events_flagged": len(kws_evs),
            "peak_vram_mb": kws_vram,
            "ram_mb": kws_ram,
        },
        "faster_whisper_tiny_multilingual_int8": {
            "slice_10m_scan_s": round(fw_10m_s, 2),
            "rtf_x": round(fw_rtf, 1),
            "est_full_movie_s": round(dur_s / max(fw_rtf, 1e-4), 1),
            "segments_transcribed": n_segs,
            "ram_mb": fw_ram,
        },
    }


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    FAIL_DIR.mkdir(parents=True, exist_ok=True)
    all_clips = json.loads(GT_PATH.read_text(encoding="utf-8"))
    test_clips = [c for c in all_clips if c["split"] == "heldout_test"]
    val_clips = [c for c in all_clips if c["split"] == "val"]
    eval_clips = val_clips + test_clips  # 12 strictly unseen clips (288.4s, 14 GT events)

    results: list[dict[str, Any]] = []
    all_failures: dict[str, list[dict]] = {}

    candidates = [
        ("CLAP-IPA Tiny (GPU FP16)", lambda cs: run_clap_ipa_candidate(cs, "tiny", True, "cuda", 0.50, 0.03)),
        ("CLAP-IPA Tiny (CPU FP32)", lambda cs: run_clap_ipa_candidate(cs, "tiny", False, "cpu", 0.50, 0.03)),
        ("CLAP-IPA Base (GPU FP16)", lambda cs: run_clap_ipa_candidate(cs, "base", True, "cuda", 0.50, 0.03)),
        ("Allosaurus IPA (CPU)", run_allosaurus_candidate),
        ("WakePhoneHuBERT INT8", run_wakephonehubert_candidate),
        ("Faster-Whisper Tiny EN (Baseline)", lambda cs: run_faster_whisper_candidate(cs, "tiny.en", False)),
        ("Faster-Whisper Tiny Multilingual (INT8)", lambda cs: run_faster_whisper_candidate(cs, "tiny", True)),
        ("Faster-Whisper Base Multilingual (INT8)", lambda cs: run_faster_whisper_candidate(cs, "base", True)),
    ]

    print(f"=== KWS TOURNAMENT ON {len(eval_clips)} UNSEEN VAL+HELDOUT CLIPS ({sum(c['duration_s'] for c in eval_clips):.1f}s) ===", flush=True)
    for name, fn in candidates:
        print(f"\n[RUN] {name}...", flush=True)
        try:
            preds, perf = fn(eval_clips)
            if preds:
                held_metrics = evaluate_split(test_clips, preds)
                comb_metrics = evaluate_split(eval_clips, preds)
                all_failures[name] = comb_metrics.pop("failures")
                held_metrics.pop("failures")
            else:
                held_metrics = {"tp": 0, "fp": 0, "fn": 12, "precision": 0.0, "recall": 0.0, "f1": 0.0, "fp_per_hour": 0.0, "temporal_coverage": 0.0, "start_mae_ms": None, "end_mae_ms": None, "per_language": {}}
                comb_metrics = held_metrics
            row = {
                "candidate": name,
                "heldout_test": held_metrics,
                "val_plus_test": comb_metrics,
                "perf": perf,
            }
            results.append(row)
            print(
                f"  -> Held-Out P={held_metrics['precision']:.3f} R={held_metrics['recall']:.3f} F1={held_metrics['f1']:.3f} "
                f"FP/hr={held_metrics['fp_per_hour']} Cov={held_metrics['temporal_coverage']:.3f} "
                f"RTF={perf['rtf_x']}x Size={perf['model_size_mb']}MB",
                flush=True,
            )
        except Exception as exc:
            print(f"  [ERR] {name}: {exc}", flush=True)
            results.append({"candidate": name, "error": str(exc)})

    print("\n[RUN] Keyword Scaling Benchmark (10 -> 5,000 keywords)...", flush=True)
    sample_a = load_audio_16k_mono(test_clips[0]["audio_path"])
    scaling = run_keyword_scaling_benchmark(sample_a)
    print("  SCALING:", json.dumps(scaling), flush=True)

    print("\n[RUN] Complete 128-Minute Movie Benchmark...", flush=True)
    movie_bench = run_full_movie_benchmark()
    print("  MOVIE:", json.dumps(movie_bench), flush=True)

    summary = {
        "dataset_clips_evaluated": len(eval_clips),
        "heldout_test_clips": len(test_clips),
        "tournament_results": results,
        "keyword_scaling_clap_ipa_tiny": scaling,
        "full_movie_benchmark": movie_bench,
    }
    (BENCH_DIR / "tournament_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (FAIL_DIR / "failure_cases.json").write_text(json.dumps(all_failures, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export CSV comparison table
    with (BENCH_DIR / "tournament_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Candidate", "Precision", "Recall", "F1", "FP_per_Hr", "Temp_Coverage", "Start_MAE_ms", "End_MAE_ms", "RTF_x", "Cold_Start_s", "Model_MB", "RAM_MB", "VRAM_MB"])
        for r in results:
            if "heldout_test" not in r:
                continue
            m = r["heldout_test"]
            p = r["perf"]
            w.writerow([
                r["candidate"], m["precision"], m["recall"], m["f1"], m["fp_per_hour"],
                m["temporal_coverage"], m["start_mae_ms"], m["end_mae_ms"],
                p["rtf_x"], p["cold_start_s"], p["model_size_mb"], p["ram_mb"], p["vram_mb"],
            ])

    print("\nTOURNAMENT_COMPLETE=True", flush=True)


if __name__ == "__main__":
    main()
