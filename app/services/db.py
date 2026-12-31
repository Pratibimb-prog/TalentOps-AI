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

CREATE TABLE IF NOT EXISTS job_profiles (
    job_id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    extraction_version TEXT NOT NULL DEFAULT '1.0',
    profile JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS candidate_profiles (
    candidate_id TEXT PRIMARY KEY,
    candidate_name TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL,
    extraction_version TEXT NOT NULL DEFAULT '1.0',
    profile JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_candidate_profiles_hash_ver
    ON candidate_profiles (content_hash, extraction_version);

CREATE TABLE IF NOT EXISTS agent_evaluations (
    eval_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    score DOUBLE PRECISION NOT NULL,
    evaluation JSONB NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'inconclusive',
    verification JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_evaluations_job_status
    ON agent_evaluations (job_id, verification_status);

CREATE TABLE IF NOT EXISTS recommendations (
    job_id TEXT PRIMARY KEY,
    recommendation JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

# In-memory fallback stores when DATABASE_URL is not configured
_job_profiles_mem: Dict[str, Dict[str, Any]] = {}
_candidate_profiles_mem: Dict[str, Dict[str, Any]] = {}
_agent_evaluations_mem: Dict[str, Dict[str, Any]] = {}
_recommendations_mem: Dict[str, Dict[str, Any]] = {}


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


def save_job_profile(profile: Dict[str, Any]) -> None:
    """Persist a structured JobProfile in PostgreSQL (or in-memory fallback)."""
    job_id = profile["job_id"]
    if not is_db_configured():
        _job_profiles_mem[job_id] = profile
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO job_profiles (job_id, content_hash, extraction_version, profile, updated_at)
                VALUES (%s, %s, %s, %s, NOW())
                ON CONFLICT (job_id) DO UPDATE SET
                    content_hash = EXCLUDED.content_hash,
                    extraction_version = EXCLUDED.extraction_version,
                    profile = EXCLUDED.profile,
                    updated_at = NOW();
                """,
                (
                    job_id,
                    profile.get("content_hash", ""),
                    profile.get("extraction_version", "1.0"),
                    Jsonb(profile),
                ),
            )
        conn.commit()


def get_job_profile(job_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a persisted JobProfile by job_id."""
    if not is_db_configured():
        return _job_profiles_mem.get(job_id)
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT profile FROM job_profiles WHERE job_id = %s;",
                (job_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    prof = row[0]
    return json.loads(prof) if isinstance(prof, str) else prof


def save_agent_evaluation(eval_data: Dict[str, Any]) -> None:
    """Persist a Candidate Evaluation Agent result in PostgreSQL (or in-memory fallback)."""
    eval_id = eval_data["eval_id"]
    if not is_db_configured():
        _agent_evaluations_mem[eval_id] = eval_data
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO agent_evaluations (
                    eval_id, job_id, candidate_id, score, evaluation, verification_status, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (eval_id) DO UPDATE SET
                    score = EXCLUDED.score,
                    evaluation = EXCLUDED.evaluation,
                    verification_status = EXCLUDED.verification_status,
                    updated_at = NOW();
                """,
                (
                    eval_id,
                    eval_data["job_id"],
                    eval_data["candidate_id"],
                    float(eval_data["score"]),
                    Jsonb(eval_data),
                    eval_data.get("verification_status", "inconclusive"),
                ),
            )
        conn.commit()


def get_agent_evaluation(eval_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a persisted agent evaluation by eval_id."""
    if not is_db_configured():
        return _agent_evaluations_mem.get(eval_id)
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT evaluation, verification_status, verification FROM agent_evaluations WHERE eval_id = %s;",
                (eval_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    ev_data, status, verification = row
    if isinstance(ev_data, str):
        ev_data = json.loads(ev_data)
    if isinstance(verification, str):
        verification = json.loads(verification)
    ev_data["verification_status"] = status
    if verification is not None:
        ev_data["verification"] = verification
    return ev_data


def update_agent_verification(
    eval_id: str,
    status: str,
    verification: Dict[str, Any],
) -> None:
    """Update the verification status and VerificationResult JSON for an evaluation."""
    if not is_db_configured():
        if eval_id in _agent_evaluations_mem:
            _agent_evaluations_mem[eval_id]["verification_status"] = status
            _agent_evaluations_mem[eval_id]["verification"] = verification
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE agent_evaluations
                SET verification_status = %s,
                    verification = %s,
                    evaluation = jsonb_set(evaluation, '{verification_status}', to_jsonb(%s::text)),
                    updated_at = NOW()
                WHERE eval_id = %s;
                """,
                (status, Jsonb(verification), status, eval_id),
            )
        conn.commit()


def get_verified_evaluations_for_job(job_id: str) -> List[Dict[str, Any]]:
    """Return only verified evaluations for a given job_id."""
    if not is_db_configured():
        return [
            ev
            for ev in _agent_evaluations_mem.values()
            if ev.get("job_id") == job_id and ev.get("verification_status") == "verified"
        ]
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT evaluation FROM agent_evaluations
                WHERE job_id = %s AND verification_status = 'verified'
                ORDER BY score DESC;
                """,
                (job_id,),
            )
            rows = cur.fetchall()
    results: List[Dict[str, Any]] = []
    for (ev_data,) in rows:
        results.append(json.loads(ev_data) if isinstance(ev_data, str) else ev_data)
    return results


def get_all_evaluations_for_job(job_id: str) -> List[Dict[str, Any]]:
    """Return all evaluations (verified and flagged) for a given job_id."""
    if not is_db_configured():
        return [
            ev for ev in _agent_evaluations_mem.values() if ev.get("job_id") == job_id
        ]
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT evaluation, verification_status, verification FROM agent_evaluations
                WHERE job_id = %s
                ORDER BY score DESC;
                """,
                (job_id,),
            )
            rows = cur.fetchall()
    results: List[Dict[str, Any]] = []
    for ev_data, status, verification in rows:
        ev = json.loads(ev_data) if isinstance(ev_data, str) else ev_data
        ev["verification_status"] = status
        if verification is not None:
            ev["verification"] = (
                json.loads(verification) if isinstance(verification, str) else verification
            )
        results.append(ev)
    return results


def save_recommendation(job_id: str, recommendation: Dict[str, Any]) -> None:
    """Persist RecruitmentRecommendation in PostgreSQL (or in-memory fallback)."""
    if not is_db_configured():
        _recommendations_mem[job_id] = recommendation
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO recommendations (job_id, recommendation, updated_at)
                VALUES (%s, %s, NOW())
                ON CONFLICT (job_id) DO UPDATE SET
                    recommendation = EXCLUDED.recommendation,
                    updated_at = NOW();
                """,
                (job_id, Jsonb(recommendation)),
            )
        conn.commit()


def get_recommendation(job_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a persisted RecruitmentRecommendation by job_id."""
    if not is_db_configured():
        return _recommendations_mem.get(job_id)
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT recommendation FROM recommendations WHERE job_id = %s;",
                (job_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    rec = row[0]
    return json.loads(rec) if isinstance(rec, str) else rec


def save_candidate_profile(profile: Dict[str, Any]) -> None:
    """Persist a structured CandidateProfile in PostgreSQL (or in-memory fallback)."""
    candidate_id = profile["candidate_id"]
    if not is_db_configured():
        _candidate_profiles_mem[candidate_id] = profile
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO candidate_profiles (
                    candidate_id, candidate_name, content_hash, extraction_version, profile, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, NOW())
                ON CONFLICT (candidate_id) DO UPDATE SET
                    candidate_name = EXCLUDED.candidate_name,
                    content_hash = EXCLUDED.content_hash,
                    extraction_version = EXCLUDED.extraction_version,
                    profile = EXCLUDED.profile,
                    updated_at = NOW();
                """,
                (
                    candidate_id,
                    profile.get("candidate_name", ""),
                    profile.get("content_hash", ""),
                    profile.get("extraction_version", "1.0"),
                    Jsonb(profile),
                ),
            )
        conn.commit()


def get_candidate_profile(candidate_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a persisted CandidateProfile by candidate_id."""
    if not is_db_configured():
        return _candidate_profiles_mem.get(candidate_id)
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT profile FROM candidate_profiles WHERE candidate_id = %s;",
                (candidate_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    prof = row[0]
    return json.loads(prof) if isinstance(prof, str) else prof


def save_agent_evaluation(eval_data: Dict[str, Any]) -> None:
    """Persist a Candidate Evaluation Agent result in PostgreSQL (or in-memory fallback)."""
    eval_id = eval_data["eval_id"]
    if not is_db_configured():
        _agent_evaluations_mem[eval_id] = eval_data
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO agent_evaluations (
                    eval_id, job_id, candidate_id, score, evaluation, verification_status, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (eval_id) DO UPDATE SET
                    score = EXCLUDED.score,
                    evaluation = EXCLUDED.evaluation,
                    verification_status = EXCLUDED.verification_status,
                    updated_at = NOW();
                """,
                (
                    eval_id,
                    eval_data["job_id"],
                    eval_data["candidate_id"],
                    float(eval_data["score"]),
                    Jsonb(eval_data),
                    eval_data.get("verification_status", "inconclusive"),
                ),
            )
        conn.commit()


def get_agent_evaluation(eval_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a persisted agent evaluation by eval_id."""
    if not is_db_configured():
        return _agent_evaluations_mem.get(eval_id)
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT evaluation, verification_status, verification FROM agent_evaluations WHERE eval_id = %s;",
                (eval_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    ev_data, status, verification = row
    if isinstance(ev_data, str):
        ev_data = json.loads(ev_data)
    if isinstance(verification, str):
        verification = json.loads(verification)
    ev_data["verification_status"] = status
    if verification is not None:
        ev_data["verification"] = verification
    return ev_data


def update_agent_verification(
    eval_id: str,
    status: str,
    verification: Dict[str, Any],
) -> None:
    """Update the verification status and VerificationResult JSON for an evaluation."""
    if not is_db_configured():
        if eval_id in _agent_evaluations_mem:
            _agent_evaluations_mem[eval_id]["verification_status"] = status
            _agent_evaluations_mem[eval_id]["verification"] = verification
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE agent_evaluations
                SET verification_status = %s,
                    verification = %s,
                    evaluation = jsonb_set(evaluation, '{verification_status}', to_jsonb(%s::text)),
                    updated_at = NOW()
                WHERE eval_id = %s;
                """,
                (status, Jsonb(verification), status, eval_id),
            )
        conn.commit()


def get_verified_evaluations_for_job(job_id: str) -> List[Dict[str, Any]]:
    """Return only verified evaluations for a given job_id."""
    if not is_db_configured():
        return [
            ev
            for ev in _agent_evaluations_mem.values()
            if ev.get("job_id") == job_id and ev.get("verification_status") == "verified"
        ]
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT evaluation FROM agent_evaluations
                WHERE job_id = %s AND verification_status = 'verified'
                ORDER BY score DESC;
                """,
                (job_id,),
            )
            rows = cur.fetchall()
    results: List[Dict[str, Any]] = []
    for (ev_data,) in rows:
        results.append(json.loads(ev_data) if isinstance(ev_data, str) else ev_data)
    return results


def get_all_evaluations_for_job(job_id: str) -> List[Dict[str, Any]]:
    """Return all evaluations (verified and flagged) for a given job_id."""
    if not is_db_configured():
        return [
            ev for ev in _agent_evaluations_mem.values() if ev.get("job_id") == job_id
        ]
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT evaluation, verification_status, verification FROM agent_evaluations
                WHERE job_id = %s
                ORDER BY score DESC;
                """,
                (job_id,),
            )
            rows = cur.fetchall()
    results: List[Dict[str, Any]] = []
    for ev_data, status, verification in rows:
        ev = json.loads(ev_data) if isinstance(ev_data, str) else ev_data
        ev["verification_status"] = status
        if verification is not None:
            ev["verification"] = (
                json.loads(verification) if isinstance(verification, str) else verification
            )
        results.append(ev)
    return results


def save_recommendation(job_id: str, recommendation: Dict[str, Any]) -> None:
    """Persist RecruitmentRecommendation in PostgreSQL (or in-memory fallback)."""
    if not is_db_configured():
        _recommendations_mem[job_id] = recommendation
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO recommendations (job_id, recommendation, updated_at)
                VALUES (%s, %s, NOW())
                ON CONFLICT (job_id) DO UPDATE SET
                    recommendation = EXCLUDED.recommendation,
                    updated_at = NOW();
                """,
                (job_id, Jsonb(recommendation)),
            )
        conn.commit()


def get_recommendation(job_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a persisted RecruitmentRecommendation by job_id."""
    if not is_db_configured():
        return _recommendations_mem.get(job_id)
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT recommendation FROM recommendations WHERE job_id = %s;",
                (job_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    rec = row[0]
    return json.loads(rec) if isinstance(rec, str) else rec


def get_candidate_profile_by_hash(
    content_hash: str, extraction_version: str
) -> Optional[Dict[str, Any]]:
    """Retrieve a CandidateProfile matching (content_hash, extraction_version) to avoid re-parsing."""
    if not is_db_configured():
        for prof in _candidate_profiles_mem.values():
            if (
                prof.get("content_hash") == content_hash
                and prof.get("extraction_version") == extraction_version
            ):
                return prof
        return None
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT profile FROM candidate_profiles
                WHERE content_hash = %s AND extraction_version = %s
                ORDER BY updated_at DESC
                LIMIT 1;
                """,
                (content_hash, extraction_version),
            )
            row = cur.fetchone()
    if not row:
        return None
    prof = row[0]
    return json.loads(prof) if isinstance(prof, str) else prof


def save_agent_evaluation(eval_data: Dict[str, Any]) -> None:
    """Persist a Candidate Evaluation Agent result in PostgreSQL (or in-memory fallback)."""
    eval_id = eval_data["eval_id"]
    if not is_db_configured():
        _agent_evaluations_mem[eval_id] = eval_data
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO agent_evaluations (
                    eval_id, job_id, candidate_id, score, evaluation, verification_status, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (eval_id) DO UPDATE SET
                    score = EXCLUDED.score,
                    evaluation = EXCLUDED.evaluation,
                    verification_status = EXCLUDED.verification_status,
                    updated_at = NOW();
                """,
                (
                    eval_id,
                    eval_data["job_id"],
                    eval_data["candidate_id"],
                    float(eval_data["score"]),
                    Jsonb(eval_data),
                    eval_data.get("verification_status", "inconclusive"),
                ),
            )
        conn.commit()


def get_agent_evaluation(eval_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a persisted agent evaluation by eval_id."""
    if not is_db_configured():
        return _agent_evaluations_mem.get(eval_id)
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT evaluation, verification_status, verification FROM agent_evaluations WHERE eval_id = %s;",
                (eval_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    ev_data, status, verification = row
    if isinstance(ev_data, str):
        ev_data = json.loads(ev_data)
    if isinstance(verification, str):
        verification = json.loads(verification)
    ev_data["verification_status"] = status
    if verification is not None:
        ev_data["verification"] = verification
    return ev_data


def update_agent_verification(
    eval_id: str,
    status: str,
    verification: Dict[str, Any],
) -> None:
    """Update the verification status and VerificationResult JSON for an evaluation."""
    if not is_db_configured():
        if eval_id in _agent_evaluations_mem:
            _agent_evaluations_mem[eval_id]["verification_status"] = status
            _agent_evaluations_mem[eval_id]["verification"] = verification
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE agent_evaluations
                SET verification_status = %s,
                    verification = %s,
                    evaluation = jsonb_set(evaluation, '{verification_status}', to_jsonb(%s::text)),
                    updated_at = NOW()
                WHERE eval_id = %s;
                """,
                (status, Jsonb(verification), status, eval_id),
            )
        conn.commit()


def get_verified_evaluations_for_job(job_id: str) -> List[Dict[str, Any]]:
    """Return only verified evaluations for a given job_id."""
    if not is_db_configured():
        return [
            ev
            for ev in _agent_evaluations_mem.values()
            if ev.get("job_id") == job_id and ev.get("verification_status") == "verified"
        ]
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT evaluation FROM agent_evaluations
                WHERE job_id = %s AND verification_status = 'verified'
                ORDER BY score DESC;
                """,
                (job_id,),
            )
            rows = cur.fetchall()
    results: List[Dict[str, Any]] = []
    for (ev_data,) in rows:
        results.append(json.loads(ev_data) if isinstance(ev_data, str) else ev_data)
    return results


def get_all_evaluations_for_job(job_id: str) -> List[Dict[str, Any]]:
    """Return all evaluations (verified and flagged) for a given job_id."""
    if not is_db_configured():
        return [
            ev for ev in _agent_evaluations_mem.values() if ev.get("job_id") == job_id
        ]
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT evaluation, verification_status, verification FROM agent_evaluations
                WHERE job_id = %s
                ORDER BY score DESC;
                """,
                (job_id,),
            )
            rows = cur.fetchall()
    results: List[Dict[str, Any]] = []
    for ev_data, status, verification in rows:
        ev = json.loads(ev_data) if isinstance(ev_data, str) else ev_data
        ev["verification_status"] = status
        if verification is not None:
            ev["verification"] = (
                json.loads(verification) if isinstance(verification, str) else verification
            )
        results.append(ev)
    return results


def save_recommendation(job_id: str, recommendation: Dict[str, Any]) -> None:
    """Persist RecruitmentRecommendation in PostgreSQL (or in-memory fallback)."""
    if not is_db_configured():
        _recommendations_mem[job_id] = recommendation
        return
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO recommendations (job_id, recommendation, updated_at)
                VALUES (%s, %s, NOW())
                ON CONFLICT (job_id) DO UPDATE SET
                    recommendation = EXCLUDED.recommendation,
                    updated_at = NOW();
                """,
                (job_id, Jsonb(recommendation)),
            )
        conn.commit()


def get_recommendation(job_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a persisted RecruitmentRecommendation by job_id."""
    if not is_db_configured():
        return _recommendations_mem.get(job_id)
    with _connect(direct=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT recommendation FROM recommendations WHERE job_id = %s;",
                (job_id,),
            )
            row = cur.fetchone()
    if not row:
        return None
    rec = row[0]
    return json.loads(rec) if isinstance(rec, str) else rec
