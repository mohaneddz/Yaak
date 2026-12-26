from __future__ import annotations

from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

from veil.db import Database
from veil.detectors.profanity_lexicon import build_keyword_entries, build_profanity_lexicon
from veil.export.renderer import _blend_feathered_roi, apply_visual_ops_to_frame
from veil.main import create_app
from veil.models import PolicyAction, TrackedBox, VisualMethod, VisualOperation, VisualTarget


def test_feathered_roi_blends_edges_and_keeps_core_obscured() -> None:
    orig = np.full((100, 100, 3), 240, dtype=np.uint8)
    filt = np.full((100, 100, 3), 20, dtype=np.uint8)
    out = _blend_feathered_roi(orig, filt)

    # Center pixel must be 100% filtered (no leak in core!)
    assert int(out[50, 50, 0]) <= 22
    # Extreme corner pixel blends softly toward original background
    assert int(out[0, 0, 0]) > 120

    # Opaque hide / blackout must remain 100% solid even at box corners (no feathering!)
    frame = np.full((120, 120, 3), 200, dtype=np.uint8)
    op = VisualOperation(
        event_id="ev1",
        category="nudity_explicit",
        action=PolicyAction.COVER_REGION,
        target=VisualTarget.SENSITIVE_REGIONS,
        method=VisualMethod.BLACKOUT,
        start_s=0.0,
        end_s=5.0,
        regions=[TrackedBox(timestamp_s=1.0, x=20, y=20, w=60, h=60)],
    )
    solid = apply_visual_ops_to_frame(frame, t=1.0, visual_ops=[op])
    assert int(solid[20, 20].max()) == 0
    assert int(solid[50, 50].max()) == 0


def test_profanity_allowlist_and_dictionary_endpoints(tmp_path: Path) -> None:
    # Unit-level allowlist filtering
    lex_all = build_profanity_lexicon(languages=["en", "darija"])
    assert "damn" in lex_all
    assert "zebi" in lex_all
    lex_filtered = build_profanity_lexicon(languages=["en", "darija"], allowed_terms=["damn", "zebi"])
    assert "damn" not in lex_filtered
    assert "zebi" not in lex_filtered

    entries = build_keyword_entries(languages=["darija"], allowed_terms=["zebi"])
    assert all(e.term != "zebi" for e in entries)

    # API-level roundtrip & dictionary inspector
    db = Database(tmp_path / "test_v110.db")
    client = TestClient(create_app(db=db))

    r_words = client.get("/api/settings/profanity/words?lang=darija")
    assert r_words.status_code == 200
    body = r_words.json()
    assert body["language"] == "darija"
    assert body["count"] >= 200

    r_put = client.put(
        "/api/settings/profanity",
        json={"languages": ["en", "darija"], "custom_terms": ["mycustombad"], "allowed_terms": ["damn"]},
    )
    assert r_put.status_code == 200
    saved = r_put.json()
    assert saved["allowed_terms"] == ["damn"]
    assert saved["builtin_counts"]["darija"] >= 200

    r_get = client.get("/api/settings/profanity")
    assert r_get.status_code == 200
    assert r_get.json()["allowed_terms"] == ["damn"]


def test_free_memory_endpoint_and_batched_person_segmenter(tmp_path: Path) -> None:
    db = Database(tmp_path / "test_mem.db")
    client = TestClient(create_app(db=db))
    r = client.post("/api/system/free-memory?unload_models=false")
    assert r.status_code == 200
    assert "vram_allocated_mb" in r.json()
