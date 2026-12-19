from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

from veil.models import EventRecord, TimeInterval
from veil.policy.manifest import merge_intervals


@dataclass
class GroundTruthAnnotation:
    category: str
    start_s: float
    end_s: float
    box: tuple[int, int, int, int] | None = None


def interval_iou(a: TimeInterval, b: TimeInterval) -> float:
    inter = max(0.0, min(a.end_s, b.end_s) - max(a.start_s, b.start_s))
    if inter <= 0.0:
        return 0.0
    union = (a.end_s - a.start_s) + (b.end_s - b.start_s) - inter
    return inter / union if union > 0 else 0.0


def evaluate_predictions_against_annotations(
    events: list[EventRecord],
    ground_truth: list[GroundTruthAnnotation],
    total_duration_s: float,
    iou_match_threshold: float = 0.25,
    dataset_kind: str = "synthetic_fixture",
) -> dict:
    """
    Compute honest per-category precision, recall, F1, false-positive rate (on negative time),
    and temporal coverage against ground-truth interval annotations.

    Explicitly tags `dataset_kind` so synthetic pipeline checks are never confused with
    real-world labeled detector validation.
    """
    categories = sorted({g.category for g in ground_truth} | {e.category for e in events})
    per_category: dict[str, dict] = {}

    for cat in categories:
        gts = [g for g in ground_truth if g.category == cat]
        preds = [e for e in events if e.category == cat]

        matched_gt: set[int] = set()
        tp = 0
        fp = 0
        matched_ious: list[float] = []

        for p in preds:
            p_iv = TimeInterval(start_s=p.start_s, end_s=p.end_s)
            best_idx = -1
            best_iou = 0.0
            for gi, g in enumerate(gts):
                if gi in matched_gt:
                    continue
                iou = interval_iou(p_iv, TimeInterval(start_s=g.start_s, end_s=g.end_s))
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi
            if best_idx >= 0 and best_iou >= iou_match_threshold:
                matched_gt.add(best_idx)
                tp += 1
                matched_ious.append(best_iou)
            else:
                fp += 1

        fn = len(gts) - len(matched_gt)
        precision = tp / float(tp + fp) if (tp + fp) > 0 else (1.0 if len(gts) == 0 else 0.0)
        recall = tp / float(tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        # Temporal coverage: fraction of ground-truth seconds covered by predicted intervals
        gt_merged = merge_intervals([TimeInterval(start_s=g.start_s, end_s=g.end_s) for g in gts])
        pred_merged = merge_intervals([TimeInterval(start_s=p.start_s, end_s=p.end_s) for p in preds])

        gt_total_s = sum(iv.end_s - iv.start_s for iv in gt_merged)
        covered_s = 0.0
        for g_iv in gt_merged:
            for p_iv in pred_merged:
                covered_s += max(0.0, min(g_iv.end_s, p_iv.end_s) - max(g_iv.start_s, p_iv.start_s))

        temporal_coverage = (covered_s / gt_total_s) if gt_total_s > 0 else 1.0

        # False positive duration rate over negative (non-GT) time
        pred_total_s = sum(iv.end_s - iv.start_s for iv in pred_merged)
        fp_duration_s = max(0.0, pred_total_s - covered_s)
        neg_duration_s = max(0.001, total_duration_s - gt_total_s)
        fp_time_rate = fp_duration_s / neg_duration_s

        per_category[cat] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "temporal_coverage": round(min(1.0, temporal_coverage), 4),
            "mean_matched_iou": round(sum(matched_ious) / len(matched_ious), 4) if matched_ious else 0.0,
            "false_positive_time_rate": round(min(1.0, fp_time_rate), 4),
        }

    return {
        "dataset_kind": dataset_kind,
        "real_world_accuracy_status": (
            "measured_user_supplied" if dataset_kind == "user_supplied_labeled" else "unmeasured"
        ),
        "per_category": per_category,
    }


def measure_magenta_mask_suppression(
    source_video: Path,
    exported_video: Path,
    sample_timestamps_s: list[float],
) -> dict:
    """
    Measure visual mask coverage on lawful synthetic magenta (#FF00FF) fixtures by
    comparing the count of high-saturation magenta pixels before vs. after export.
    Returns suppression_ratio in [0, 1] (1.0 = 100% of synthetic marker pixels masked).
    """
    lower = np.array([140, 150, 150], dtype=np.uint8)
    upper = np.array([168, 255, 255], dtype=np.uint8)

    def count_magenta(video_path: Path, t: float) -> int:
        cap = cv2.VideoCapture(str(video_path))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                return 0
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, lower, upper)
            return int(np.count_nonzero(mask))
        finally:
            cap.release()

    src_total = 0
    exp_total = 0
    for t in sample_timestamps_s:
        src_total += count_magenta(source_video, t)
        exp_total += count_magenta(exported_video, t)

    suppression = 1.0 - (exp_total / float(src_total)) if src_total > 0 else 1.0
    return {
        "source_marker_pixels": src_total,
        "exported_marker_pixels": exp_total,
        "visual_mask_coverage": round(max(0.0, min(1.0, suppression)), 4),
    }
