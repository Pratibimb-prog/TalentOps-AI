"""Neon Postgres persistence service using psycopg3."""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import psycopg
from dotenv import load_dotenv
from psycopg.types.json import Jsonb

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analyses (
    analysis_id TEXT PRIMARY KEY,
    candidate TEXT NOT NULL DEFAULT '',
    payload JSONB NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_analyses_active
    ON analyses (is_active, created_at DESC);

CREATE TABLE IF NOT EXISTS evaluations (
    analysis_id TEXT PRIMARY KEY REFERENCES analyses(analysis_id) ON DELETE CASCADE,
    score DOUBLE PRECISION NOT NULL,
    details JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def get_database_url(direct: bool = False) -> Optional[str]:
    """Return the Neon Postgres connection URL from environment / .env."""
    load_dotenv(override=False)
    if direct:
        url = os.getenv("DATABASE_URL_UNPOOLED") or os.getenv("DATABASE_URL")
    else:
        url = os.getenv("DATABASE_URL") or os.getenv("DATABASE_URL_UNPOOLED")
    return url.strip() if url and url.strip() else None


def is_db_configured() -> bool:
    return get_database_url() is not None


def _connect(direct: bool = False) -> psycopg.Connection:
    url = get_database_url(direct=direct)
    if not url:
        raise RuntimeError("DATABASE_URL is not configured.")
    return psycopg.connect(url)


def init_db() -> bool:
    """Create tables if they do not exist using the direct (unpooled) connection."""
    if not is_db_configured():
        logger.info("DATABASE_URL not set; skipping Postgres initialization.")
        return False
    with _connect(direct=True) as conn:
        with conn.cursor() as cur:
            cur.execute(_SCHEMA_SQL)
        conn.commit()
    logger.info("Neon Postgres schema initialized.")
    return True


def check_connection() -> Dict[str, Any]:
    """Verify live Neon Postgres connectivity without exposing credentials."""
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database(), version();")
            row = cur.fetchone()
    return {
        "connected": True,
        "database": row[0] if row else None,
        "version": row[1] if row else None,
    }


def save_analyses_batch(results: List[Tuple[str, Dict[str, Any]]]) -> None:
    """Deactivate previous active analyses and upsert the current batch."""
    if not is_db_configured():
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE analyses SET is_active = FALSE, updated_at = NOW() WHERE is_active = TRUE;")
            for analysis_id, payload in results:
                candidate = payload.get("candidate", "")
                cur.execute(
                    """
                    INSERT INTO analyses (analysis_id, candidate, payload, is_active, updated_at)
                    VALUES (%s, %s, %s, TRUE, NOW())
                    ON CONFLICT (analysis_id) DO UPDATE SET
                        candidate = EXCLUDED.candidate,
                        payload = EXCLUDED.payload,
                        is_active = TRUE,
                        updated_at = NOW();
                    """,
                    (analysis_id, candidate, Jsonb(payload)),
                )
        conn.commit()


def get_analysis_by_id(analysis_id: str) -> Optional[Dict[str, Any]]:
    """Fetch an active analysis payload by ID from Postgres."""
    if not is_db_configured():
        return None
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT payload FROM analyses WHERE analysis_id = %s AND is_active = TRUE;",
                (analysis_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    payload = row[0]
    if isinstance(payload, str):
        return json.loads(payload)
    return payload


def invalidate_analysis(analysis_id: str) -> None:
    """Mark an analysis inactive in Postgres."""
    if not is_db_configured():
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE analyses SET is_active = FALSE, updated_at = NOW() WHERE analysis_id = %s;",
                (analysis_id,),
            )
        conn.commit()


def save_evaluation(analysis_id: str, score: float, details: Dict[str, Any]) -> None:
    """Persist candidate score and explainable evaluation details."""
    if not is_db_configured():
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO evaluations (analysis_id, score, details, updated_at)
                VALUES (%s, %s, %s, NOW())
                ON CONFLICT (analysis_id) DO UPDATE SET
                    score = EXCLUDED.score,
                    details = EXCLUDED.details,
                    updated_at = NOW();
                """,
                (analysis_id, float(score), Jsonb(details)),
            )
        conn.commit()


def get_evaluation(analysis_id: str) -> Optional[Tuple[float, Dict[str, Any]]]:
    """Fetch a persisted score and evaluation details by analysis_id."""
    if not is_db_configured():
        return None
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT score, details FROM evaluations WHERE analysis_id = %s;",
                (analysis_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    score, details = row
    if isinstance(details, str):
        details = json.loads(details)
    return float(score), details
