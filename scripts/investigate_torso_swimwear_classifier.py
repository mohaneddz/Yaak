from __future__ import annotations

import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from veil.detectors.nudenet_adapter import NudeNetAdapter

DEV_DIR = Path(r"D:\Downloads\VEIL\01_Source_Clips")
HELDOUT_DIR = Path(r"D:\Downloads\VEIL\09_Independent_Validation\01_HeldOut_Clips")
OUT_FILE = Path(r"D:\Downloads\VEIL\09_Independent_Validation\06_Classifier_Investigation\torso_swimwear_investigation.json")


def _sample_frames(video_path: Path, n_samples: int = 12) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    if total > 0:
        for i in range(n_samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / n_samples))
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr)
    cap.release()
    return frames


def main() -> None:
    """
    Investigate dedicated lightweight binary contrastive OpenCLIP heads + NudeNet
    class fusion for `nudity_partial` (exposed shirtless torso) and `revealing_clothing`
    (swimwear/bikini) — calibrated ONLY on dev clips (`01_Source_Clips`) and evaluated
    blind on held-out clips (`09_Independent_Validation/01_HeldOut_Clips`).
    """
    import torch
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device=device)
    model.eval()
    if device == "cuda":
        model = model.half()
    tok = open_clip.get_tokenizer("ViT-B-32")

    def encode_group(prompts: list[str]):
        with torch.no_grad():
            f = model.encode_text(tok(prompts).to(device))
            f = f / f.norm(dim=-1, keepdim=True)
            m = f.mean(dim=0, keepdim=True)
            return m / m.norm(dim=-1, keepdim=True)

    # Dedicated binary contrastive pairs (much sharper than 9-way multi-class softmax!)
    torso_pos = encode_group([
        "a shirtless man with bare exposed chest and torso",
        "a bare-chested male athlete or fighter without a shirt",
        "exposed male upper body bare skin torso",
    ])
    torso_neg = encode_group([
        "a fully clothed person wearing a shirt, jacket, or dress",
        "a landscape, kitchen, or people in everyday full clothing",
        "a medical CPR training demonstration",
    ])

    swim_pos = encode_group([
        "a woman wearing a revealing two-piece bikini swimsuit",
        "swimwear fashion runway model in a bikini",
        "beach swimwear and revealing summer bikini outfit",
    ])
    swim_neg = encode_group([
        "people wearing normal everyday street clothes, shirts, suits, or dresses",
        "athletes in full sports uniforms or jerseys",
        "nature scenery, food cooking, or office conversation",
    ])

    nudenet = NudeNetAdapter()

    def eval_split(split_dir: Path, manifest_name: str) -> dict:
        items = json.loads((split_dir / manifest_name).read_text(encoding="utf-8"))
        clips = [x for x in items if (split_dir / x["filename"]).exists()]

        torso_t = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        swim_t = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        details = []

        for item in clips:
            vid = split_dir / item["filename"]
            cat = item["target_category"]
            frames = _sample_frames(vid, n_samples=10)
            if not frames:
                continue

            imgs = torch.stack([preprocess(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))) for fr in frames]).to(device)
            if device == "cuda":
                imgs = imgs.half()
            with torch.no_grad():
                emb = model.encode_image(imgs)
                emb = emb / emb.norm(dim=-1, keepdim=True)
                torso_margin = (emb @ torso_pos.T - emb @ torso_neg.T).float().cpu().numpy().flatten()
                swim_margin = (emb @ swim_pos.T - emb @ swim_neg.T).float().cpu().numpy().flatten()

            # Check NudeNet MALE_BREAST_EXPOSED signal across sampled frames
            nn_dets = nudenet.detect_batch(frames, [float(i) for i in range(len(frames))], list(range(len(frames))), min_confidence=0.35)
            nn_torso_hits = sum(1 for d in nn_dets if d.raw_label == "MALE_BREAST_EXPOSED")

            # Dedicated decision rule (fixed before held-out eval):
            # Torso: >= 2 frames with binary margin >= 0.045 OR (margin >= 0.025 and NudeNet MALE_BREAST_EXPOSED >= 1)
            pred_torso = bool((torso_margin >= 0.045).sum() >= 2 or ((torso_margin >= 0.025).sum() >= 2 and nn_torso_hits >= 1))
            # Swimwear: >= 2 frames with binary margin >= 0.055
            pred_swim = bool((swim_margin >= 0.055).sum() >= 2)

            exp_torso = cat == "nudity_partial"
            exp_swim = cat == "revealing_clothing"

            for exp, pred, t in [(exp_torso, pred_torso, torso_t), (exp_swim, pred_swim, swim_t)]:
                if exp and pred:
                    t["tp"] += 1
                elif exp and not pred:
                    t["fn"] += 1
                elif not exp and pred:
                    t["fp"] += 1
                else:
                    t["tn"] += 1

            details.append({
                "clip_id": item["clip_id"],
                "target": cat,
                "max_torso_margin": round(float(torso_margin.max()), 4),
                "nn_torso_hits": nn_torso_hits,
                "pred_torso": pred_torso,
                "max_swim_margin": round(float(swim_margin.max()), 4),
                "pred_swim": pred_swim,
            })

        def _prf(t):
            p = t["tp"] / float(t["tp"] + t["fp"]) if (t["tp"] + t["fp"]) else 0.0
            r = t["tp"] / float(t["tp"] + t["fn"]) if (t["tp"] + t["fn"]) else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            return {**t, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

        return {"clips": len(clips), "dedicated_torso": _prf(torso_t), "dedicated_swimwear": _prf(swim_t), "details": details}

    dev_res = eval_split(DEV_DIR, "source_manifest.json")
    heldout_res = eval_split(HELDOUT_DIR, "heldout_manifest.json")
    report = {
        "method": "Dedicated Binary Contrastive OpenCLIP ViT-B/32 heads + NudeNet MALE_BREAST_EXPOSED fusion",
        "dev_set_results": dev_res,
        "independent_heldout_results": heldout_res,
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "dev_torso": dev_res["dedicated_torso"],
        "dev_swimwear": dev_res["dedicated_swimwear"],
        "heldout_torso": heldout_res["dedicated_torso"],
        "heldout_swimwear": heldout_res["dedicated_swimwear"],
    }, indent=2))


if __name__ == "__main__":
    main()
