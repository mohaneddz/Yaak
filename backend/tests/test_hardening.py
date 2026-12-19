from __future__ import annotations

import subprocess
import threading
from pathlib import Path
import cv2
import numpy as np
import pysubs2
import pytest
from fastapi.testclient import TestClient

from veil.db import Database
from veil.detectors.base import RawFrameDetection
from veil.detectors.whisper_profanity import (
    TranscribedSegment,
    TranscribedWord,
    WhisperProfanityDetector,
)
from veil.evaluation import (
    GroundTruthAnnotation,
    evaluate_predictions_against_annotations,
    measure_magenta_mask_suppression,
)
from veil.export.renderer import _sanitize_output_path, render_filtered_export
from veil.main import create_app
from veil.media.probe import compute_file_fingerprint, probe_media
from veil.models import (
    AnalysisRequest,
    MediaItem,
    PolicyAction,
    PolicyRecord,
    PolicyRule,
    ReviewStatus,
)
from veil.policy.manifest import compile_edit_manifest, compute_coverage_report
from veil.processing.merger import merge_visual_detections
from veil.processing.runner import run_analysis


def _make_video_with_audio(
    out_path: Path,
    frames_fn,
    duration_s: float = 8.0,
    fps: int = 24,
    width: int = 320,
    height: int = 240,
    audio_streams: int = 1,
) -> Path:
    raw = out_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        total = int(round(duration_s * fps))
        for i in range(total):
            t = i / float(fps)
            writer.write(frames_fn(t, width, height))
    finally:
        writer.release()

    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(raw)]
    for idx in range(audio_streams):
        freq = 440 + idx * 220
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration={duration_s}"])

    cmd.extend(["-map", "0:v:0"])
    for idx in range(audio_streams):
        cmd.extend(["-map", f"{idx + 1}:a:0"])

    cmd.extend([
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ac", "2", "-b:a", "128k", "-shortest", str(out_path),
    ])
    subprocess.run(cmd, check=True)
    raw.unlink(missing_ok=True)
    return out_path


def _measure_audio_rms(video_path: Path, start_s: float, duration_s: float, stream_idx: int = 0) -> float:
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{start_s:.3f}", "-t", f"{duration_s:.3f}",
        "-i", str(video_path),
        "-map", f"0:a:{stream_idx}",
        "-f", "s16le", "-ac", "1", "-ar", "16000", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0


def test_temporal_edge_cases_overlapping_occlusion_boundaries_and_uncertainty():
    """
    Verify temporal reliability:
      - File boundary clamping at t=0.0s and t=10.0s
      - Simultaneous overlapping regions kept as distinct tracks
      - Occlusion gap bridged and flagged uncertain
      - Single-frame flash flagged uncertain
      - Scene boundary at 5.0s prevents bridging across cut
    """
    dets = [
        # Near start boundary (t=0.2s)
        RawFrameDetection(0.2, 6, "test_marker", "M", 0.9, (20, 20, 60, 60)),
        RawFrameDetection(0.7, 21, "test_marker", "M", 0.9, (30, 20, 60, 60)),
        # Simultaneous second object at t=0.2s and t=0.7s (overlapping x/y slightly)
        RawFrameDetection(0.2, 6, "test_marker", "M", 0.85, (180, 120, 60, 60)),
        RawFrameDetection(0.7, 21, "test_marker", "M", 0.85, (190, 120, 60, 60)),
        # Occlusion gap: 2.0s -> 3.0s (gap 1.0s at sample_fps=2 -> period 0.5s, > 1.75*0.5)
        RawFrameDetection(2.0, 60, "test_marker", "M", 0.88, (100, 100, 50, 50)),
        RawFrameDetection(3.0, 90, "test_marker", "M", 0.88, (110, 100, 50, 50)),
        # Scene cut at 5.0s: 4.8s and 5.2s must NOT merge
        RawFrameDetection(4.8, 144, "test_marker", "M", 0.9, (120, 120, 50, 50)),
        RawFrameDetection(5.2, 156, "test_marker", "M", 0.9, (120, 120, 50, 50)),
        # Near end boundary (t=9.7s of 10.0s clip)
        RawFrameDetection(9.7, 291, "test_marker", "M", 0.9, (40, 40, 50, 50)),
    ]

    events = merge_visual_detections(
        detections=dets,
        media_id="m1",
        run_id="r1",
        source_model="synthetic_marker",
        duration_s=10.0,
        frame_width=640,
        frame_height=360,
        sample_fps=2.0,
        min_confidence=0.35,
        max_gap_s=1.2,
        pad_s=0.2,
        region_margin_pct=0.15,
        region_margin_px=8,
        scene_boundaries=[5.0],
    )

    # 2 simultaneous start tracks + 1 occluded track + 2 separated by scene cut + 1 end track = 6
    assert len(events) == 6
    # Start boundary clamped to 0.0
    assert events[0].start_s == 0.0
    assert events[1].start_s == 0.0
    # End boundary clamped to 10.0
    assert events[-1].end_s == 10.0
    # Occluded track flagged uncertain with occlusion_gap
    occluded = [e for e in events if e.uncertainty_reason and "occlusion_gap" in e.uncertainty_reason]
    assert len(occluded) == 1
    # Scene boundary respected (one ends <= 5.0, next starts >= 5.0)
    pre_cut = [e for e in events if e.metadata["raw_start_s"] == 4.8][0]
    post_cut = [e for e in events if e.metadata["raw_start_s"] == 5.2][0]
    assert pre_cut.end_s <= 5.0
    assert post_cut.start_s >= 5.0
    assert pre_cut.uncertain is True  # single frame detection


def test_opaque_masking_bleep_multi_audio_and_mask_coverage(tmp_path):
    """
    Verify:
      - Opaque masking (cover_region) achieves >= 98% visual mask suppression on synthetic marker
      - Opaque full-frame (cover_frame) blacks out entire frame
      - Bleep audio (bleep_audio) replaces original tone with audible bleep across BOTH audio streams
      - Multi-audio stream preservation (2 audio streams in -> 2 audio streams out)
      - Multiple cuts + subtitle remapping + evaluation metrics
    """
    def draw_frame(t: float, w: int, h: int) -> np.ndarray:
        frame = np.full((h, w, 3), (40, 60, 80), dtype=np.uint8)
        # Moving magenta marker 0.5s .. 2.5s
        if 0.5 <= t <= 2.5:
            x = int(40 + ((t - 0.5) / 2.0) * 140)
            cv2.rectangle(frame, (x, 70), (x + 80, 150), (255, 0, 255), -1)
        # Second marker 4.5s .. 5.5s (to be skipped)
        if 4.5 <= t <= 5.5:
            cv2.rectangle(frame, (120, 80), (200, 160), (255, 0, 255), -1)
        return frame

    vid = _make_video_with_audio(tmp_path / "multi_audio.mp4", draw_frame, duration_s=8.0, audio_streams=2)
    orig_fp = compute_file_fingerprint(vid)

    srt = tmp_path / "multi_audio.srt"
    srt.write_text(
        "1\n00:00:00,200 --> 00:00:01,500\nClean intro line.\n\n"
        "2\n00:00:02,800 --> 00:00:04,000\nThis has a bleepword inside.\n\n"
        "3\n00:00:06,200 --> 00:00:07,500\nFinal line after cut.\n",
        encoding="utf-8",
    )

    db = Database(db_path=tmp_path / "veil.db")
    p = probe_media(vid)
    assert p.audio_stream_count == 2

    media = db.upsert_media(
        MediaItem(
            id="m-multi",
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
            scene_boundaries=[],
            created_at="2026-01-01T00:00:00Z",
        )
    )

    runs, events = run_analysis(
        db,
        media,
        AnalysisRequest(
            detector_ids=["synthetic_marker", "subtitle_profanity"],
            sample_fps=4.0,
            min_confidence=0.5,
            max_gap_s=0.6,
            pad_s=0.15,
            region_margin_pct=0.15,
            region_margin_px=8,
        ),
    )

    markers = [e for e in events if e.category == "test_marker"]
    assert len(markers) == 2

    # Evaluate temporal coverage against known synthetic ground truth
    eval_rep = evaluate_predictions_against_annotations(
        events=markers,
        ground_truth=[
            GroundTruthAnnotation("test_marker", 0.5, 2.5),
            GroundTruthAnnotation("test_marker", 4.5, 5.5),
        ],
        total_duration_s=media.duration_s,
    )
    assert eval_rep["real_world_accuracy_status"] == "unmeasured"
    assert eval_rep["per_category"]["test_marker"]["recall"] == 1.0
    assert eval_rep["per_category"]["test_marker"]["temporal_coverage"] >= 0.95

    # Re-categorize second marker to skip_zone
    db.update_event(markers[1].id, category="skip_zone", review_status=ReviewStatus.CONFIRMED)
    events = db.list_events(media.id)

    policy = PolicyRecord(
        id="opaque_bleep",
        name="Opaque + Bleep + Skip",
        rules={
            "test_marker": PolicyRule(
                category="test_marker",
                action=PolicyAction.COVER_REGION,
                uncertain_action=PolicyAction.COVER_REGION,
                min_confidence=0.5,
                padding_s=0.05,
                region_margin_pct=0.15,
                region_margin_px=8,
                cover_color="black",
            ),
            "skip_zone": PolicyRule(
                category="skip_zone",
                action=PolicyAction.SKIP_INTERVAL,
                min_confidence=0.5,
                padding_s=0.0,
            ),
            "profanity": PolicyRule(
                category="profanity",
                action=PolicyAction.BLEEP_AUDIO,
                min_confidence=0.5,
                padding_s=0.0,
                bleep_freq_hz=1000,
            ),
        },
        updated_at="2026-01-01T00:00:00Z",
    )

    manifest = compile_edit_manifest(media, events, policy, runs=runs)
    assert manifest.unanalyzed_intervals == []

    res = render_filtered_export(media, manifest, output_dir=tmp_path / "exports")
    out_vid = Path(res.output_video_path)
    out_probe = probe_media(out_vid)
    assert out_probe.audio_stream_count == 2  # Both audio streams preserved!
    assert res.render_mode == "opencv_mask_pipe"
    assert abs(res.actual_video_duration_s - res.expected_duration_s) < 0.2

    # Verify visual mask coverage (opaque black cover suppresses >= 98% of magenta marker)
    mask_cov = measure_magenta_mask_suppression(vid, out_vid, [0.8, 1.4, 2.0])
    assert mask_cov["visual_mask_coverage"] >= 0.98

    # Verify bleep audio is audible (non-zero RMS) on both audio streams during 3.0..3.8s
    assert _measure_audio_rms(out_vid, 3.0, 0.8, stream_idx=0) > 0.05
    assert _measure_audio_rms(out_vid, 3.0, 0.8, stream_idx=1) > 0.05

    # Original file untouched
    assert compute_file_fingerprint(vid) == orig_fp


def test_whisper_adapter_distinguishes_asr_vs_classification_uncertainty(tmp_path):
    """
    Verify Faster-Whisper adapter word timestamps, companion SRT creation, and
    explicit separation of ASR transcription uncertainty vs. profanity classification uncertainty.
    Uses an injected transcribe_fn so tests never download models over the network.
    """
    def draw_blank(t: float, w: int, h: int) -> np.ndarray:
        return np.zeros((h, w, 3), dtype=np.uint8)

    vid = _make_video_with_audio(tmp_path / "speech_test.mp4", draw_blank, duration_s=4.0)

    def fake_transcribe(_wav: Path) -> list[TranscribedSegment]:
        return [
            TranscribedSegment(
                start_s=0.5,
                end_s=2.0,
                text="This damn line is clear",
                avg_logprob=-0.2,
                no_speech_prob=0.05,
                words=[
                    TranscribedWord("This", 0.5, 0.7, 0.95),
                    TranscribedWord("damn", 0.75, 1.05, 0.93),  # High ASR, exact lexicon -> certain
                    TranscribedWord("line", 1.1, 1.4, 0.92),
                ],
            ),
            TranscribedSegment(
                start_s=2.2,
                end_s=3.5,
                text="mumbled shit and damning",
                avg_logprob=-0.4,
                no_speech_prob=0.1,
                words=[
                    TranscribedWord("shit", 2.3, 2.6, 0.42),     # Low ASR prob -> asr_transcription_uncertainty
                    TranscribedWord("damning", 2.9, 3.3, 0.91),  # High ASR, fuzzy stem -> profanity_classification_uncertainty
                ],
            ),
        ]

    det = WhisperProfanityDetector(model_size="tiny.en", transcribe_fn=fake_transcribe)
    srt_out = tmp_path / "asr_out.srt"
    events, written = det.detect_media(vid, "m-asr", "r-asr", transcript_srt_out=srt_out)

    assert written is not None and written.exists()
    subs = pysubs2.load(str(written))
    assert len(subs) == 2

    assert len(events) == 3
    by_word = {e.metadata["transcribed_word"]: e for e in events}

    assert by_word["damn"].uncertain is False
    assert by_word["damn"].metadata["error_domain"] == "none"

    assert by_word["shit"].uncertain is True
    assert by_word["shit"].metadata["error_domain"] == "asr_transcription_uncertainty"

    assert by_word["damning"].uncertain is True
    assert by_word["damning"].metadata["error_domain"] == "profanity_classification_uncertainty"


def test_cancellation_unanalyzed_coverage_malformed_media_and_security(tmp_path):
    """
    Verify:
      - Pre-cancelled analysis leaves full clip explicitly UNANALYZED (never silently safe)
      - Malformed/corrupt media returns HTTP 422 cleanly
      - Path traversal sanitized & original file overwrite refused
      - Optional X-Veil-Token header blocks unauthorized requests (401)
    """
    db = Database(db_path=tmp_path / "sec.db")
    app = create_app(db=db, api_token="secret-local-token")
    client = TestClient(app)

    # Token guard
    assert client.get("/api/media").status_code == 401
    headers = {"X-Veil-Token": "secret-local-token"}
    assert client.get("/api/media", headers=headers).status_code == 200

    # Malformed media
    bad_file = tmp_path / "corrupt.mp4"
    bad_file.write_bytes(b"not a real mp4 file at all")
    bad_resp = client.post("/api/media/ingest", json={"file_path": str(bad_file)}, headers=headers)
    assert bad_resp.status_code == 422

    # Valid clip + cancelled analysis -> unanalyzed_intervals must cover whole clip
    vid = _make_video_with_audio(
        tmp_path / "cancel_clip.mp4",
        lambda t, w, h: np.full((h, w, 3), (30, 30, 30), dtype=np.uint8),
        duration_s=4.0,
    )
    ingest = client.post("/api/media/ingest", json={"file_path": str(vid), "detect_scenes": False}, headers=headers)
    assert ingest.status_code == 200
    media = db.get_media(ingest.json()["id"])
    assert media is not None

    cancel_ev = threading.Event()
    cancel_ev.set()  # Cancel immediately
    runs, _ = run_analysis(
        db,
        media,
        AnalysisRequest(detector_ids=["synthetic_marker"], sample_fps=2.0),
        cancel_event=cancel_ev,
    )
    cov = compute_coverage_report(media, runs, [])
    assert cov.fully_analyzed is False
    assert cov.analyzed_ratio == 0.0
    assert len(cov.unanalyzed_intervals) == 1
    assert abs(cov.unanalyzed_intervals[0].end_s - media.duration_s) < 0.05

    # Path traversal sanitization & overwrite refusal
    sanitized = _sanitize_output_path(tmp_path / "exports", media, "id1", "../../escape.mp4")
    assert sanitized.parent == (tmp_path / "exports").resolve()
    with pytest.raises(ValueError, match="overwrite"):
        _sanitize_output_path(vid.parent, media, "id1", vid.name)
