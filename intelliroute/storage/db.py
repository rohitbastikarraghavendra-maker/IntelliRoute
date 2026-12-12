"""SQLite persistence for prompts, model responses and user feedback.

prompts    one row per analysed prompt (language, English text, complexity, routing decision)
responses  one row per model call for a prompt: the first answer, overrides, escalations and
           automatic fallbacks, each with tokens, cost, latency and the user's feedback
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS prompts (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT NOT NULL,
    input_mode        TEXT NOT NULL,
    original_text     TEXT NOT NULL,
    language_code     TEXT NOT NULL,
    english_text      TEXT NOT NULL,
    complexity        TEXT NOT NULL,
    confidence        REAL,
    probabilities     TEXT,
    recommended_model TEXT,
    routing           TEXT,
    analysis_ms       REAL
);

CREATE TABLE IF NOT EXISTS responses (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_id         INTEGER NOT NULL REFERENCES prompts(id),
    created_at        TEXT NOT NULL,
    attempt_no        INTEGER NOT NULL,
    model_id          TEXT NOT NULL,
    provider          TEXT NOT NULL,
    route_reason      TEXT NOT NULL,   -- initial | override | escalation | user_choice | fallback
    was_recommended   INTEGER NOT NULL,
    status            TEXT NOT NULL,   -- ok | error
    response_text     TEXT,
    response_language TEXT,
    translated_text   TEXT,
    input_tokens      INTEGER,
    output_tokens     INTEGER,
    cost_usd          REAL,
    baseline_cost_usd REAL,
    latency_ms        REAL,
    translation_ms    REAL,
    error             TEXT,
    fallback_from     TEXT,
    feedback          TEXT,            -- satisfied | not_satisfied
    feedback_comment  TEXT,
    feedback_at       TEXT
);

CREATE INDEX IF NOT EXISTS idx_responses_prompt ON responses(prompt_id);
"""

# Columns added after the first release; created on start-up when an older database lacks them.
MIGRATIONS = {
    "prompts": {
        "preference": "TEXT NOT NULL DEFAULT 'balanced'",
        "classification_ms": "REAL",
        "routing_ms": "REAL",
        "embedding": "BLOB",
    },
    "responses": {
        "cache_source_id": "INTEGER",
        "cache_similarity": "REAL",
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            for table, columns in MIGRATIONS.items():
                existing = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")}
                for name, decl in columns.items():
                    if name not in existing:
                        self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def _query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    # ------------------------------------------------------------------ prompts
    def create_prompt(self, analysis: dict, routing: dict, embedding: np.ndarray | None = None) -> int:
        c = analysis["complexity"]
        t = analysis["timings"]
        blob = np.asarray(embedding, dtype=np.float32).tobytes() if embedding is not None else None
        cur = self._execute(
            """INSERT INTO prompts (created_at, input_mode, original_text, language_code, english_text,
                   complexity, confidence, probabilities, recommended_model, routing, analysis_ms,
                   preference, classification_ms, routing_ms, embedding)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (_now(), analysis["input_mode"], analysis["original_text"], analysis["language"]["code"],
             analysis["english_text"], c["label"], c["confidence"], json.dumps(c["probabilities"]),
             routing.get("recommended_model"), json.dumps(routing), t.get("total_ms"),
             routing.get("preference", "balanced"), t.get("classification_ms"), t.get("routing_ms"), blob),
        )
        return int(cur.lastrowid)

    def update_routing(self, prompt_id: int, routing: dict) -> None:
        """Replace a prompt's routing decision (the user changed the routing preference)."""
        self._execute(
            "UPDATE prompts SET recommended_model = ?, routing = ?, preference = ?, routing_ms = ? WHERE id = ?",
            (routing.get("recommended_model"), json.dumps(routing), routing.get("preference", "balanced"),
             routing.get("routing_ms"), prompt_id),
        )

    def get_prompt(self, prompt_id: int) -> dict | None:
        rows = self._query("SELECT * FROM prompts WHERE id = ?", (prompt_id,))
        if not rows:
            return None
        return self._decode_prompt(rows[0])

    @staticmethod
    def _decode_prompt(row: dict) -> dict:
        row["probabilities"] = json.loads(row["probabilities"] or "{}")
        row["routing"] = json.loads(row["routing"] or "{}")
        row.pop("embedding", None)
        return row

    # ------------------------------------------------------------------ responses
    def create_response(self, **fields) -> int:
        fields.setdefault("created_at", _now())
        columns = ", ".join(fields)
        placeholders = ", ".join("?" for _ in fields)
        cur = self._execute(f"INSERT INTO responses ({columns}) VALUES ({placeholders})", tuple(fields.values()))
        return int(cur.lastrowid)

    def get_response(self, response_id: int) -> dict | None:
        rows = self._query("SELECT * FROM responses WHERE id = ?", (response_id,))
        return rows[0] if rows else None

    def list_responses(self, prompt_id: int) -> list[dict]:
        return self._query("SELECT * FROM responses WHERE prompt_id = ? ORDER BY attempt_no", (prompt_id,))

    def next_attempt_no(self, prompt_id: int) -> int:
        rows = self._query("SELECT COALESCE(MAX(attempt_no), 0) AS n FROM responses WHERE prompt_id = ?",
                           (prompt_id,))
        return int(rows[0]["n"]) + 1

    def set_feedback(self, response_id: int, satisfied: bool, comment: str | None) -> None:
        self._execute(
            "UPDATE responses SET feedback = ?, feedback_comment = ?, feedback_at = ? WHERE id = ?",
            ("satisfied" if satisfied else "not_satisfied", comment or None, _now(), response_id),
        )

    def latency_stats(self, window: int = 50) -> dict:
        """Average latency of the most recent successful calls, per (model, complexity)."""
        rows = self._query(
            """SELECT model_id, complexity, COUNT(*) AS n, AVG(latency_ms) AS avg_latency_ms FROM (
                   SELECT r.model_id, p.complexity, r.latency_ms,
                          ROW_NUMBER() OVER (PARTITION BY r.model_id, p.complexity ORDER BY r.id DESC) AS rn
                   FROM responses r JOIN prompts p ON p.id = r.prompt_id
                   WHERE r.status = 'ok')
               WHERE rn <= ? GROUP BY model_id, complexity""",
            (window,),
        )
        return {(r["model_id"], r["complexity"]): {"n": r["n"], "avg_latency_ms": r["avg_latency_ms"]}
                for r in rows}

    # ------------------------------------------------------------------ budget (Phase-I feature)
    def month_spend(self, now: datetime | None = None) -> float:
        now = now or datetime.now(timezone.utc)
        month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
        rows = self._query("SELECT COALESCE(SUM(cost_usd), 0) AS s FROM responses WHERE status = 'ok' "
                           "AND created_at >= ?", (month_start,))
        return float(rows[0]["s"])

    # ------------------------------------------------------------------ analytics (feature 12)
    def analytics_rows(self) -> list[dict]:
        """One row per model call (successful, failed or cached), joined with its prompt."""
        return self._query(
            """SELECT r.id AS response_id, r.prompt_id, r.created_at, r.attempt_no, r.model_id, r.provider,
                      r.route_reason, r.was_recommended, r.status, r.input_tokens, r.output_tokens, r.cost_usd,
                      r.baseline_cost_usd, r.latency_ms, r.translation_ms, r.feedback, r.error,
                      r.cache_similarity, p.complexity, p.confidence, p.language_code, p.input_mode,
                      p.preference, p.recommended_model, p.classification_ms, p.routing_ms,
                      p.original_text, p.english_text
               FROM responses r JOIN prompts p ON p.id = r.prompt_id
               ORDER BY r.id"""
        )

    def prompt_count(self) -> int:
        return int(self._query("SELECT COUNT(*) AS n FROM prompts")[0]["n"])

    def routing_overhead(self) -> dict:
        rows = self._query("SELECT AVG(classification_ms) AS c, AVG(routing_ms) AS r, "
                           "MAX(classification_ms + routing_ms) AS m FROM prompts WHERE routing_ms IS NOT NULL")
        r = rows[0]
        return {"avg_classification_ms": r["c"], "avg_routing_ms": r["r"], "max_decision_ms": r["m"]}

    # ------------------------------------------------------------------ history (feature 14)
    def search_history(self, query: str = "", complexity: str | None = None, model_id: str | None = None,
                       feedback: str | None = None, limit: int = 50) -> list[dict]:
        sql = ["SELECT DISTINCT p.* FROM prompts p LEFT JOIN responses r ON r.prompt_id = p.id WHERE 1=1"]
        params: list = []
        if query.strip():
            like = f"%{query.strip()}%"
            sql.append("AND (p.original_text LIKE ? OR p.english_text LIKE ? OR r.response_text LIKE ? "
                       "OR r.translated_text LIKE ?)")
            params += [like] * 4
        if complexity:
            sql.append("AND p.complexity = ?")
            params.append(complexity)
        if model_id:
            sql.append("AND r.model_id = ?")
            params.append(model_id)
        if feedback:
            sql.append("AND r.feedback = ?")
            params.append(feedback)
        sql.append("ORDER BY p.id DESC LIMIT ?")
        params.append(limit)
        prompts = [self._decode_prompt(r) for r in self._query(" ".join(sql), tuple(params))]
        for p in prompts:
            p["responses"] = self.list_responses(p["id"])
        return prompts

    # ------------------------------------------------------------------ cache (feature 14)
    def cache_candidates(self, ttl_hours: float) -> list[dict]:
        """The latest good answer per prompt: successful, not rejected by the user, not itself a cache copy."""
        since = (datetime.now(timezone.utc) - timedelta(hours=ttl_hours)).isoformat(timespec="seconds")
        rows = self._query(
            """SELECT p.id AS prompt_id, p.english_text, p.embedding, r.id AS response_id, r.model_id,
                      r.created_at, r.response_text
               FROM prompts p JOIN responses r ON r.prompt_id = p.id
               WHERE r.status = 'ok' AND r.route_reason != 'cache'
                 AND (r.feedback IS NULL OR r.feedback = 'satisfied') AND r.created_at >= ?
                 AND r.id = (SELECT MAX(r2.id) FROM responses r2 WHERE r2.prompt_id = p.id AND r2.status = 'ok'
                             AND r2.route_reason != 'cache'
                             AND (r2.feedback IS NULL OR r2.feedback = 'satisfied'))""",
            (since,),
        )
        for row in rows:
            blob = row.pop("embedding")
            row["embedding"] = np.frombuffer(blob, dtype=np.float32) if blob else None
        return rows
