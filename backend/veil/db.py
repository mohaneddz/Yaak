from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from veil.config import DB_PATH, ensure_dirs
from veil.models import (
    AnalysisRunRecord,
    EventRecord,
    MediaItem,
    PolicyAction,
    PolicyRecord,
    PolicyRule,
    ReviewStatus,
    TimeInterval,
    TrackedBox,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


DEFAULT_POLICY_RULES: dict[str, PolicyRule] = {
    "nudity_explicit": PolicyRule(
        category="nudity_explicit",
        action=PolicyAction.BLUR_REGION,
        uncertain_action=PolicyAction.BLUR_REGION,
        min_confidence=0.35,
        padding_s=0.25,
        region_margin_pct=0.15,
        region_margin_px=10,
        blur_strength=30,
    ),
    "nudity_partial": PolicyRule(
        category="nudity_partial",
        action=PolicyAction.MANUAL_REVIEW,
        uncertain_action=PolicyAction.MANUAL_REVIEW,
        min_confidence=0.45,
        padding_s=0.15,
        region_margin_pct=0.12,
        region_margin_px=8,
        blur_strength=25,
    ),
    "kissing": PolicyRule(
        category="kissing",
        action=PolicyAction.SKIP_INTERVAL,
        uncertain_action=PolicyAction.BLUR_REGION,
        min_confidence=0.36,
        padding_s=0.2,
    ),
    "intimacy": PolicyRule(
        category="intimacy",
        action=PolicyAction.IGNORE,
        uncertain_action=PolicyAction.MANUAL_REVIEW,
        min_confidence=0.45,
        padding_s=0.2,
        blur_strength=30,
    ),
    "revealing_clothing": PolicyRule(
        category="revealing_clothing",
        action=PolicyAction.IGNORE,
        uncertain_action=PolicyAction.IGNORE,
        min_confidence=0.5,
        padding_s=0.1,
    ),
    "sexual_activity": PolicyRule(
        category="sexual_activity",
        action=PolicyAction.COVER_FRAME,
        uncertain_action=PolicyAction.OBSCURE_FRAME,
        min_confidence=0.45,
        padding_s=0.3,
        blur_strength=35,
    ),
    "suggestive_scene": PolicyRule(
        category="suggestive_scene",
        action=PolicyAction.IGNORE,
        uncertain_action=PolicyAction.IGNORE,
        min_confidence=0.5,
        padding_s=0.2,
    ),
    "inappropriate_audio": PolicyRule(
        category="inappropriate_audio",
        action=PolicyAction.MUTE_AUDIO,
        uncertain_action=PolicyAction.MANUAL_REVIEW,
        min_confidence=0.55,
        padding_s=0.15,
    ),
    "profanity": PolicyRule(
        category="profanity",
        action=PolicyAction.MUTE_AUDIO,
        uncertain_action=PolicyAction.MUTE_AUDIO,
        min_confidence=0.5,
        padding_s=0.05,
        replacement_text="[REDACTED]",
    ),
    "test_marker": PolicyRule(
        category="test_marker",
        action=PolicyAction.BLUR_REGION,
        uncertain_action=PolicyAction.COVER_REGION,
        min_confidence=0.5,
        padding_s=0.1,
        region_margin_pct=0.1,
        region_margin_px=6,
        blur_strength=25,
    ),
}


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS media_items (
    id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL,
    filename TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    duration_s REAL NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    fps REAL NOT NULL,
    video_codec TEXT,
    audio_codec TEXT,
    has_audio INTEGER NOT NULL,
    audio_stream_count INTEGER NOT NULL DEFAULT 0,
    audio_sample_rate INTEGER,
    audio_channels INTEGER,
    browser_compatible INTEGER NOT NULL DEFAULT 1,
    embedded_subtitle_count INTEGER NOT NULL DEFAULT 0,
    subtitle_path TEXT,
    scene_boundaries_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_media_fingerprint ON media_items(fingerprint);

CREATE TABLE IF NOT EXISTS analysis_runs (
    id TEXT PRIMARY KEY,
    media_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    detector_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    settings_hash TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    status TEXT NOT NULL,
    event_count INTEGER NOT NULL DEFAULT 0,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    frame_count INTEGER NOT NULL DEFAULT 0,
    analyzed_intervals_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY(media_id) REFERENCES media_items(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_analysis_cache
    ON analysis_runs(fingerprint, detector_id, model_version, settings_hash);

CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    media_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    category TEXT NOT NULL,
    raw_label TEXT NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    confidence REAL NOT NULL,
    source_model TEXT NOT NULL,
    tracked_regions_json TEXT NOT NULL DEFAULT '[]',
    review_status TEXT NOT NULL DEFAULT 'pending',
    uncertain INTEGER NOT NULL DEFAULT 0,
    uncertainty_reason TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(media_id) REFERENCES media_items(id) ON DELETE CASCADE,
    FOREIGN KEY(run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_events_media ON events(media_id);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);

CREATE TABLE IF NOT EXISTS policies (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    rules_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


BUILTIN_POLICY_IDS = {"default", "strict", "maximum"}


def build_builtin_profiles() -> list[tuple[str, str, dict]]:
    def _make_profile(overrides: dict[str, tuple[PolicyAction, PolicyAction, float]]) -> dict:
        base = {k: v.model_copy(deep=True) for k, v in DEFAULT_POLICY_RULES.items()}
        for cat, (act, uact, pad) in overrides.items():
            if cat in base:
                raw = base[cat].model_dump()
                raw["action"] = act
                raw["uncertain_action"] = uact
                raw["padding_s"] = pad
                for f in ("enabled", "visual_target", "visual_method", "audio_action", "subtitle_action"):
                    raw.pop(f, None)
                base[cat] = PolicyRule(**raw)
        return {k: v.model_dump() for k, v in base.items()}

    return [
        ("default", "Balanced", _make_profile({})),
        (
            "strict",
            "Strict (Whole-Person)",
            _make_profile({
                "nudity_explicit": (PolicyAction.COVER_PERSON, PolicyAction.COVER_PERSON, 0.35),
                "nudity_partial": (PolicyAction.BLUR_PERSON, PolicyAction.MANUAL_REVIEW, 0.25),
                "revealing_clothing": (PolicyAction.BLUR_PERSON, PolicyAction.IGNORE, 0.20),
                "kissing": (PolicyAction.SKIP_INTERVAL, PolicyAction.OBSCURE_FRAME, 0.30),
                "sexual_activity": (PolicyAction.SKIP_INTERVAL, PolicyAction.COVER_FRAME, 0.40),
                "suggestive_scene": (PolicyAction.OBSCURE_FRAME, PolicyAction.IGNORE, 0.25),
                "profanity": (PolicyAction.BLEEP_AUDIO, PolicyAction.MUTE_AUDIO, 0.08),
                "inappropriate_audio": (PolicyAction.MUTE_AUDIO, PolicyAction.MUTE_AUDIO, 0.20),
            }),
        ),
        (
            "maximum",
            "Maximum (Zero-Exposure)",
            _make_profile({
                "nudity_explicit": (PolicyAction.SKIP_INTERVAL, PolicyAction.COVER_FRAME, 0.50),
                "nudity_partial": (PolicyAction.COVER_PERSON, PolicyAction.COVER_PERSON, 0.35),
                "revealing_clothing": (PolicyAction.COVER_PERSON, PolicyAction.BLUR_PERSON, 0.30),
                "kissing": (PolicyAction.SKIP_INTERVAL, PolicyAction.SKIP_INTERVAL, 0.40),
                "sexual_activity": (PolicyAction.SKIP_INTERVAL, PolicyAction.SKIP_INTERVAL, 0.50),
                "suggestive_scene": (PolicyAction.COVER_FRAME, PolicyAction.OBSCURE_FRAME, 0.35),
                "profanity": (PolicyAction.MUTE_AUDIO, PolicyAction.MUTE_AUDIO, 0.12),
                "inappropriate_audio": (PolicyAction.SKIP_INTERVAL, PolicyAction.MUTE_AUDIO, 0.30),
            }),
        ),
        ("custom", "Custom", _make_profile({})),
    ]


class Database:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or DB_PATH
        if db_path is None:
            ensure_dirs()
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe additive migrations for existing v0.1 databases
            _ensure_column(conn, "media_items", "audio_stream_count", "INTEGER NOT NULL DEFAULT 0")
            _ensure_column(conn, "media_items", "browser_compatible", "INTEGER NOT NULL DEFAULT 1")
            _ensure_column(conn, "media_items", "embedded_subtitle_count", "INTEGER NOT NULL DEFAULT 0")
            _ensure_column(conn, "analysis_runs", "analyzed_intervals_json", "TEXT NOT NULL DEFAULT '[]'")
            _ensure_column(conn, "events", "uncertain", "INTEGER NOT NULL DEFAULT 0")
            _ensure_column(conn, "events", "uncertainty_reason", "TEXT")
            _ensure_column(conn, "policies", "conservative_scene_protection", "INTEGER NOT NULL DEFAULT 0")

            builtin_profiles = build_builtin_profiles()
            for pid, pname, prules in builtin_profiles:
                row = conn.execute("SELECT id, name, rules_json FROM policies WHERE id = ?", (pid,)).fetchone()
                if row is None:
                    default_cons = 1 if pid in ("strict", "maximum") else 0
                    conn.execute(
                        "INSERT INTO policies (id, name, rules_json, updated_at, conservative_scene_protection) VALUES (?, ?, ?, ?, ?)",
                        (pid, pname, json.dumps(prules), utc_now(), default_cons),
                    )
                else:
                    cur_rules = json.loads(row["rules_json"] or "{}")
                    changed = False
                    for cat, rdict in prules.items():
                        if cat not in cur_rules:
                            cur_rules[cat] = rdict
                            changed = True
                    new_name = pname if (pid == "default" and row["name"] == "Default Local Policy") else row["name"]
                    if changed or new_name != row["name"]:
                        conn.execute(
                            "UPDATE policies SET name = ?, rules_json = ?, updated_at = ? WHERE id = ?",
                            (new_name, json.dumps(cur_rules), utc_now(), pid),
                        )

    # --- Media ---
    def upsert_media(self, item: MediaItem) -> MediaItem:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO media_items (
                    id, file_path, filename, fingerprint, file_size_bytes,
                    duration_s, width, height, fps, video_codec, audio_codec,
                    has_audio, audio_stream_count, audio_sample_rate, audio_channels,
                    browser_compatible, embedded_subtitle_count, subtitle_path,
                    scene_boundaries_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    file_path = excluded.file_path,
                    subtitle_path = excluded.subtitle_path,
                    scene_boundaries_json = excluded.scene_boundaries_json,
                    audio_stream_count = excluded.audio_stream_count,
                    browser_compatible = excluded.browser_compatible,
                    embedded_subtitle_count = excluded.embedded_subtitle_count
                """,
                (
                    item.id,
                    item.file_path,
                    item.filename,
                    item.fingerprint,
                    item.file_size_bytes,
                    item.duration_s,
                    item.width,
                    item.height,
                    item.fps,
                    item.video_codec,
                    item.audio_codec,
                    1 if item.has_audio else 0,
                    item.audio_stream_count,
                    item.audio_sample_rate,
                    item.audio_channels,
                    1 if item.browser_compatible else 0,
                    item.embedded_subtitle_count,
                    item.subtitle_path,
                    json.dumps(item.scene_boundaries),
                    item.created_at,
                ),
            )
        return item

    def _row_to_media(self, row: sqlite3.Row) -> MediaItem:
        return MediaItem(
            id=row["id"],
            file_path=row["file_path"],
            filename=row["filename"],
            fingerprint=row["fingerprint"],
            file_size_bytes=row["file_size_bytes"],
            duration_s=row["duration_s"],
            width=row["width"],
            height=row["height"],
            fps=row["fps"],
            video_codec=row["video_codec"],
            audio_codec=row["audio_codec"],
            has_audio=bool(row["has_audio"]),
            audio_stream_count=int(row["audio_stream_count"] or (1 if row["has_audio"] else 0)),
            audio_sample_rate=row["audio_sample_rate"],
            audio_channels=row["audio_channels"],
            browser_compatible=bool(row["browser_compatible"]),
            embedded_subtitle_count=int(row["embedded_subtitle_count"] or 0),
            subtitle_path=row["subtitle_path"],
            scene_boundaries=json.loads(row["scene_boundaries_json"] or "[]"),
            created_at=row["created_at"],
        )

    def get_media(self, media_id: str) -> MediaItem | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM media_items WHERE id = ?", (media_id,)).fetchone()
            return self._row_to_media(row) if row else None

    def find_media_by_fingerprint(self, fingerprint: str) -> MediaItem | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM media_items WHERE fingerprint = ? ORDER BY created_at DESC LIMIT 1",
                (fingerprint,),
            ).fetchone()
            return self._row_to_media(row) if row else None

    def list_media(self) -> list[MediaItem]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM media_items ORDER BY created_at DESC").fetchall()
            return [self._row_to_media(r) for r in rows]

    def update_media_subtitle(self, media_id: str, subtitle_path: str | None) -> MediaItem | None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE media_items SET subtitle_path = ? WHERE id = ?",
                (subtitle_path, media_id),
            )
        return self.get_media(media_id)

    def update_media_scenes(self, media_id: str, boundaries: list[float]) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE media_items SET scene_boundaries_json = ? WHERE id = ?",
                (json.dumps(boundaries), media_id),
            )

    # --- Analysis Runs & Cache ---
    def _row_to_run(self, row: sqlite3.Row, cached: bool = False) -> AnalysisRunRecord:
        raw_intervals = json.loads(row["analyzed_intervals_json"] or "[]")
        return AnalysisRunRecord(
            id=row["id"],
            media_id=row["media_id"],
            fingerprint=row["fingerprint"],
            detector_id=row["detector_id"],
            model_version=row["model_version"],
            settings_hash=row["settings_hash"],
            settings=json.loads(row["settings_json"] or "{}"),
            status=row["status"],
            cached=cached,
            event_count=row["event_count"],
            duration_ms=row["duration_ms"],
            frame_count=row["frame_count"],
            analyzed_intervals=[TimeInterval(**iv) for iv in raw_intervals],
            created_at=row["created_at"],
        )

    def find_cached_run(
        self,
        fingerprint: str,
        detector_id: str,
        model_version: str,
        settings_hash: str,
    ) -> AnalysisRunRecord | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM analysis_runs
                WHERE fingerprint = ? AND detector_id = ? AND model_version = ?
                  AND settings_hash = ? AND status = 'completed'
                ORDER BY created_at DESC LIMIT 1
                """,
                (fingerprint, detector_id, model_version, settings_hash),
            ).fetchone()
            return self._row_to_run(row, cached=True) if row else None

    def save_analysis_run(self, run: AnalysisRunRecord) -> AnalysisRunRecord:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO analysis_runs (
                    id, media_id, fingerprint, detector_id, model_version,
                    settings_hash, settings_json, status, event_count,
                    duration_ms, frame_count, analyzed_intervals_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.id,
                    run.media_id,
                    run.fingerprint,
                    run.detector_id,
                    run.model_version,
                    run.settings_hash,
                    json.dumps(run.settings),
                    run.status,
                    run.event_count,
                    run.duration_ms,
                    run.frame_count,
                    json.dumps([iv.model_dump() for iv in run.analyzed_intervals]),
                    run.created_at,
                ),
            )
        return run

    def list_runs_for_media(self, media_id: str) -> list[AnalysisRunRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_runs WHERE media_id = ? ORDER BY created_at DESC",
                (media_id,),
            ).fetchall()
            return [self._row_to_run(r) for r in rows]

    # --- Events ---
    def _row_to_event(self, row: sqlite3.Row) -> EventRecord:
        raw_regions = json.loads(row["tracked_regions_json"] or "[]")
        return EventRecord(
            id=row["id"],
            media_id=row["media_id"],
            run_id=row["run_id"],
            category=row["category"],
            raw_label=row["raw_label"],
            start_s=row["start_s"],
            end_s=row["end_s"],
            confidence=row["confidence"],
            source_model=row["source_model"],
            tracked_regions=[TrackedBox(**b) for b in raw_regions],
            review_status=ReviewStatus(row["review_status"]),
            uncertain=bool(row["uncertain"]),
            uncertainty_reason=row["uncertainty_reason"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    def replace_events_for_detector(
        self,
        media_id: str,
        detector_source_model: str,
        new_events: list[EventRecord],
        preserve_manual: bool = True,
    ) -> None:
        with self.connect() as conn:
            if preserve_manual:
                conn.execute(
                    """
                    DELETE FROM events
                    WHERE media_id = ? AND source_model = ?
                      AND COALESCE(json_extract(metadata_json, '$.manual_edited'), 0) != 1
                    """,
                    (media_id, detector_source_model),
                )
            else:
                conn.execute(
                    "DELETE FROM events WHERE media_id = ? AND source_model = ?",
                    (media_id, detector_source_model),
                )
            for ev in new_events:
                conn.execute(
                    """
                    INSERT INTO events (
                        id, media_id, run_id, category, raw_label, start_s, end_s,
                        confidence, source_model, tracked_regions_json, review_status,
                        uncertain, uncertainty_reason, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.id,
                        ev.media_id,
                        ev.run_id,
                        ev.category,
                        ev.raw_label,
                        ev.start_s,
                        ev.end_s,
                        ev.confidence,
                        ev.source_model,
                        json.dumps([b.model_dump() for b in ev.tracked_regions]),
                        ev.review_status.value,
                        1 if ev.uncertain else 0,
                        ev.uncertainty_reason,
                        json.dumps(ev.metadata),
                    ),
                )

    def clear_analysis_cache(self, media_id: str | None = None, preserve_manual: bool = True) -> dict:
        with self.connect() as conn:
            if media_id:
                if preserve_manual:
                    ev_del = conn.execute(
                        """
                        DELETE FROM events WHERE media_id = ?
                          AND COALESCE(json_extract(metadata_json, '$.manual_edited'), 0) != 1
                        """,
                        (media_id,),
                    ).rowcount
                    # Keep anchor run rows referenced by preserved manual events, invalidating their cache hash
                    conn.execute(
                        """
                        UPDATE analysis_runs SET settings_hash = 'manual_preserved', status = 'manual_anchor'
                        WHERE media_id = ? AND id IN (SELECT DISTINCT run_id FROM events WHERE media_id = ?)
                        """,
                        (media_id, media_id),
                    )
                    run_del = conn.execute(
                        """
                        DELETE FROM analysis_runs WHERE media_id = ?
                          AND id NOT IN (SELECT DISTINCT run_id FROM events WHERE media_id = ?)
                        """,
                        (media_id, media_id),
                    ).rowcount
                else:
                    ev_del = conn.execute("DELETE FROM events WHERE media_id = ?", (media_id,)).rowcount
                    run_del = conn.execute("DELETE FROM analysis_runs WHERE media_id = ?", (media_id,)).rowcount
            else:
                if preserve_manual:
                    ev_del = conn.execute(
                        "DELETE FROM events WHERE COALESCE(json_extract(metadata_json, '$.manual_edited'), 0) != 1"
                    ).rowcount
                    conn.execute(
                        """
                        UPDATE analysis_runs SET settings_hash = 'manual_preserved', status = 'manual_anchor'
                        WHERE id IN (SELECT DISTINCT run_id FROM events)
                        """
                    )
                    run_del = conn.execute(
                        "DELETE FROM analysis_runs WHERE id NOT IN (SELECT DISTINCT run_id FROM events)"
                    ).rowcount
                else:
                    ev_del = conn.execute("DELETE FROM events").rowcount
                    run_del = conn.execute("DELETE FROM analysis_runs").rowcount
            return {"deleted_runs": run_del, "deleted_events": ev_del}

    def count_analysis_runs(self) -> int:
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM analysis_runs").fetchone()
            return int(row["c"]) if row else 0

    def list_events(self, media_id: str, run_id: str | None = None) -> list[EventRecord]:
        with self.connect() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM events WHERE media_id = ? AND run_id = ? ORDER BY start_s ASC",
                    (media_id, run_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM events WHERE media_id = ? ORDER BY start_s ASC",
                    (media_id,),
                ).fetchall()
            return [self._row_to_event(r) for r in rows]

    def get_event(self, event_id: str) -> EventRecord | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
            return self._row_to_event(row) if row else None

    def update_event(
        self,
        event_id: str,
        review_status: ReviewStatus | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
        category: str | None = None,
    ) -> EventRecord | None:
        ev = self.get_event(event_id)
        if not ev:
            return None
        new_status = review_status or ev.review_status
        new_start = start_s if start_s is not None else ev.start_s
        new_end = end_s if end_s is not None else ev.end_s
        if new_end <= new_start:
            raise ValueError("Event end_s must be strictly greater than start_s")
        new_cat = category if category is not None else ev.category
        new_meta = dict(ev.metadata)
        new_meta["manual_edited"] = True
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE events
                SET review_status = ?, start_s = ?, end_s = ?, category = ?, metadata_json = ?
                WHERE id = ?
                """,
                (new_status.value, new_start, new_end, new_cat, json.dumps(new_meta), event_id),
            )
        return self.get_event(event_id)

    # --- Policies ---
    def _row_to_policy(self, row: sqlite3.Row) -> PolicyRecord:
        raw_rules = json.loads(row["rules_json"] or "{}")
        rules = {k: PolicyRule(**v) for k, v in raw_rules.items()}
        keys = row.keys()
        cons_val = bool(row["conservative_scene_protection"]) if "conservative_scene_protection" in keys else (row["id"] in ("strict", "maximum"))
        return PolicyRecord(
            id=row["id"],
            name=row["name"],
            rules=rules,
            updated_at=row["updated_at"],
            is_builtin=row["id"] in BUILTIN_POLICY_IDS,
            conservative_scene_protection=cons_val,
        )

    def delete_policy(self, policy_id: str) -> bool:
        if policy_id in BUILTIN_POLICY_IDS:
            raise ValueError("Built-in presets cannot be deleted")
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM policies WHERE id = ?", (policy_id,))
            return cur.rowcount > 0

    def reset_builtin_policy(self, policy_id: str) -> PolicyRecord:
        match = next((p for p in build_builtin_profiles() if p[0] == policy_id), None)
        if not match:
            raise ValueError(f"'{policy_id}' is not a resettable built-in preset")
        pid, pname, prules = match
        pol = PolicyRecord(
            id=pid,
            name=pname,
            rules={k: PolicyRule(**v) for k, v in prules.items()},
            updated_at=utc_now(),
            is_builtin=pid in BUILTIN_POLICY_IDS,
        )
        return self.save_policy(pol)

    def get_app_setting(self, key: str, default: object = None) -> object:
        with self.connect() as conn:
            row = conn.execute("SELECT value_json FROM app_settings WHERE key = ?", (key,)).fetchone()
            return json.loads(row["value_json"]) if row else default

    def save_app_setting(self, key: str, value: object) -> object:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), utc_now()),
            )
        return value

    def get_policy(self, policy_id: str = "default") -> PolicyRecord | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM policies WHERE id = ?", (policy_id,)).fetchone()
            return self._row_to_policy(row) if row else None

    def list_policies(self) -> list[PolicyRecord]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM policies ORDER BY id ASC").fetchall()
            return [self._row_to_policy(r) for r in rows]

    def save_policy(self, policy: PolicyRecord) -> PolicyRecord:
        payload = {k: v.model_dump() for k, v in policy.rules.items()}
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO policies (id, name, rules_json, updated_at, conservative_scene_protection)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    rules_json = excluded.rules_json,
                    updated_at = excluded.updated_at,
                    conservative_scene_protection = excluded.conservative_scene_protection
                """,
                (
                    policy.id,
                    policy.name,
                    json.dumps(payload),
                    policy.updated_at,
                    1 if policy.conservative_scene_protection else 0,
                ),
            )
        return policy

    # --- App Settings (Custom Profanity Dictionaries & Playback Resume) ---
    def get_profanity_settings(self) -> dict:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = 'profanity_settings'"
            ).fetchone()
            if not row:
                return {"languages": ["en", "fr", "ar", "darija"], "custom_terms": [], "allowed_terms": []}
            data = json.loads(row["value_json"] or "{}")
            return {
                "languages": data.get("languages") or ["en", "fr", "ar", "darija"],
                "custom_terms": data.get("custom_terms") or [],
                "allowed_terms": data.get("allowed_terms") or [],
            }

    def save_profanity_settings(
        self,
        languages: list[str],
        custom_terms: list[str],
        allowed_terms: list[str] | None = None,
    ) -> dict:
        payload = {
            "languages": [l.strip().lower() for l in languages if l.strip()],
            "custom_terms": [t.strip() for t in custom_terms if t.strip()],
            "allowed_terms": [t.strip() for t in (allowed_terms or []) if t.strip()],
        }
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES ('profanity_settings', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (json.dumps(payload), utc_now()),
            )
        return payload

    def batch_update_events(self, event_ids: list[str], review_status: ReviewStatus) -> int:
        if not event_ids:
            return 0
        placeholders = ",".join("?" for _ in event_ids)
        with self.connect() as conn:
            cur = conn.execute(
                f"UPDATE events SET review_status = ? WHERE id IN ({placeholders})",
                [review_status.value, *event_ids],
            )
            return cur.rowcount

    def delete_media(self, media_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM media_items WHERE id = ?", (media_id,))
            return cur.rowcount > 0

    def delete_media_batch(self, media_ids: list[str]) -> int:
        if not media_ids:
            return 0
        placeholders = ",".join("?" for _ in media_ids)
        with self.connect() as conn:
            cur = conn.execute(f"DELETE FROM media_items WHERE id IN ({placeholders})", media_ids)
            return cur.rowcount

    def clear_all_media(self) -> int:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM media_items")
            return cur.rowcount

    def delete_event(self, event_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
            return cur.rowcount > 0
            return cur.rowcount
