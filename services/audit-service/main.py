"""RAGnarok Audit & Query Logging Service — logs queries, responses, and latency metrics."""

import os
import io
import csv
import uuid
import json
from typing import Optional

import psycopg2
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

app = FastAPI(title="RAGnarok Audit Service", version="1.0.0")

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://ragnarok:ragnarok_secret@localhost:5432/ragnarok")


from psycopg2 import pool as pg_pool

_pool = None


def _get_pool():
    global _pool
    if _pool is None:
        _pool = pg_pool.ThreadedConnectionPool(1, 10, dsn=DATABASE_URL)
    return _pool


def get_db():
    return _get_pool().getconn()


def release_db(conn):
    """Return a connection to the pool, clearing any leftover transaction state."""
    try:
        conn.rollback()
    except Exception:
        pass
    _get_pool().putconn(conn)


class AuditLogRequest(BaseModel):
    request_id: Optional[str] = None
    user_id: str
    username: Optional[str] = None
    tenant_id: Optional[str] = "default"
    query_text: str
    response_text: Optional[str] = None
    chunks_retrieved: Optional[list] = None
    confidence_score: Optional[float] = None
    confidence_level: Optional[str] = None
    latency_ms: Optional[int] = None
    model_used: Optional[str] = None


class EscalationRequest(BaseModel):
    query_id: str
    reason: Optional[str] = None
    requested_by: Optional[str] = None


class ResolveEscalationRequest(BaseModel):
    resolution: Optional[str] = None


class ChatSessionUpsert(BaseModel):
    user_id: str
    username: Optional[str] = None
    title: Optional[str] = "New Chat"
    messages: Optional[list] = []


@app.on_event("startup")
async def startup():
    """Keep existing dev volumes compatible with the assessment features."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS escalation_status VARCHAR(20) DEFAULT 'NONE'")
        cur.execute("ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS escalation_reason TEXT")
        cur.execute("ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS escalation_requested_by VARCHAR(255)")
        cur.execute("ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS escalated_at TIMESTAMP WITH TIME ZONE")
        cur.execute("ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS resolved_at TIMESTAMP WITH TIME ZONE")
        cur.execute("ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS escalation_resolution TEXT")
        cur.execute("ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(255) DEFAULT 'default'")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_id ON audit_logs(tenant_id)")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id UUID PRIMARY KEY,
                user_id VARCHAR(255) NOT NULL,
                username VARCHAR(255),
                title VARCHAR(255) DEFAULT 'New Chat',
                messages JSONB DEFAULT '[]',
                created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
            )
        """)
        # Self-heal columns on any pre-existing chat_sessions table that was
        # first created with an older/incomplete schema (otherwise inserts that
        # reference these columns fail with 500 "column does not exist").
        cur.execute("ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS username VARCHAR(255)")
        cur.execute("ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS title VARCHAR(255) DEFAULT 'New Chat'")
        cur.execute("ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS messages JSONB DEFAULT '[]'")
        cur.execute("ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()")
        cur.execute("ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chat_sessions_user_id ON chat_sessions(user_id)")
        conn.commit()
    finally:
        release_db(conn)


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "audit-service"}


@app.post("/log")
async def create_log(req: AuditLogRequest):
    """Log a query and its response to PostgreSQL."""
    log_id = req.request_id or str(uuid.uuid4())
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO audit_logs (id, user_id, username, query_text, response_text,
               chunks_retrieved, confidence_score, confidence_level, latency_ms, model_used,
               escalation_status, tenant_id)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (log_id, req.user_id, req.username, req.query_text, req.response_text,
             json.dumps(req.chunks_retrieved or []), req.confidence_score,
             req.confidence_level, req.latency_ms, req.model_used,
             "PENDING" if req.confidence_level == "LOW" else "NONE",
             req.tenant_id or "default"),
        )
        conn.commit()
    finally:
        release_db(conn)

    return {"status": "logged", "log_id": log_id}


@app.get("/logs")
async def get_logs(limit: int = 50, tenant_id: Optional[str] = None):
    """Retrieve recent audit logs (optionally scoped to a tenant)."""
    conn = get_db()
    try:
        cur = conn.cursor()
        if tenant_id:
            cur.execute(
                """SELECT id, user_id, username, query_text, response_text,
                          confidence_score, confidence_level, latency_ms, model_used,
                          escalation_status, created_at
                   FROM audit_logs WHERE COALESCE(tenant_id, 'default') = %s
                   ORDER BY created_at DESC LIMIT %s""",
                (tenant_id, limit),
            )
        else:
            cur.execute(
                """SELECT id, user_id, username, query_text, response_text,
                          confidence_score, confidence_level, latency_ms, model_used,
                          escalation_status, created_at
                   FROM audit_logs ORDER BY created_at DESC LIMIT %s""",
                (limit,),
            )
        rows = cur.fetchall()
        return {
            "logs": [
                {
                    "id": str(row[0]),
                    "user_id": row[1],
                    "username": row[2],
                    "query_text": row[3],
                    "response_text": (row[4] or "")[:500],
                    "confidence_score": row[5],
                    "confidence_level": row[6],
                    "latency_ms": row[7],
                    "model_used": row[8],
                    "escalation_status": row[9],
                    "created_at": row[10].isoformat() if row[10] else None,
                }
                for row in rows
            ],
            "total": len(rows),
        }
    finally:
        release_db(conn)


@app.get("/logs/stats")
async def get_stats(tenant_id: Optional[str] = None):
    """Get query statistics (optionally scoped to a tenant)."""
    conn = get_db()
    try:
        cur = conn.cursor()
        where = "WHERE COALESCE(tenant_id, 'default') = %s" if tenant_id else ""
        params = (tenant_id,) if tenant_id else ()
        cur.execute(f"""
            SELECT
                COUNT(*) as total_queries,
                AVG(latency_ms) as avg_latency,
                AVG(confidence_score) as avg_confidence,
                COUNT(CASE WHEN confidence_level = 'HIGH' THEN 1 END) as high_confidence,
                COUNT(CASE WHEN confidence_level = 'MEDIUM' THEN 1 END) as medium_confidence,
                COUNT(CASE WHEN confidence_level = 'LOW' THEN 1 END) as low_confidence,
                COUNT(CASE WHEN escalation_status = 'PENDING' THEN 1 END) as pending_escalations,
                COUNT(CASE WHEN escalation_status = 'RESOLVED' THEN 1 END) as resolved_escalations
            FROM audit_logs {where}
        """, params)
        row = cur.fetchone()
        return {
            "total_queries": row[0],
            "avg_latency_ms": round(row[1], 2) if row[1] else 0,
            "avg_confidence": round(row[2], 4) if row[2] else 0,
            "confidence_distribution": {
                "HIGH": row[3],
                "MEDIUM": row[4],
                "LOW": row[5],
            },
            "escalations": {
                "PENDING": row[6],
                "RESOLVED": row[7],
            },
        }
    finally:
        release_db(conn)


@app.post("/escalations")
async def create_escalation(req: EscalationRequest):
    """Mark a query for human review."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """UPDATE audit_logs
               SET escalation_status = 'PENDING',
                   escalation_reason = %s,
                   escalation_requested_by = %s,
                   escalated_at = COALESCE(escalated_at, NOW())
               WHERE id = %s
               RETURNING id""",
            (req.reason or "Manual human review requested", req.requested_by, req.query_id),
        )
        row = cur.fetchone()
        if not row:
            cur.execute(
                """INSERT INTO audit_logs (id, user_id, username, query_text, escalation_status,
                   escalation_reason, escalation_requested_by, escalated_at)
                   VALUES (%s, %s, %s, %s, 'PENDING', %s, %s, NOW())""",
                (req.query_id, req.requested_by or "unknown", req.requested_by,
                 "Escalated from chat response", req.reason or "Manual human review requested",
                 req.requested_by),
            )
        conn.commit()
    finally:
        release_db(conn)

    return {"status": "PENDING", "query_id": req.query_id}


@app.get("/escalations")
async def list_escalations(status: str = "PENDING", limit: int = 50):
    """Return escalated queries for admin review."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """SELECT id, username, query_text, response_text, confidence_score,
                      confidence_level, escalation_reason, escalation_requested_by,
                      escalated_at, resolved_at, escalation_resolution
               FROM audit_logs
               WHERE escalation_status = %s
               ORDER BY COALESCE(escalated_at, created_at) DESC
               LIMIT %s""",
            (status, limit),
        )
        rows = cur.fetchall()
        return {
            "escalations": [
                {
                    "id": str(row[0]),
                    "username": row[1],
                    "query_text": row[2],
                    "response_text": (row[3] or "")[:500],
                    "confidence_score": row[4],
                    "confidence_level": row[5],
                    "reason": row[6],
                    "requested_by": row[7],
                    "escalated_at": row[8].isoformat() if row[8] else None,
                    "resolved_at": row[9].isoformat() if row[9] else None,
                    "resolution": row[10],
                }
                for row in rows
            ]
        }
    finally:
        release_db(conn)


@app.post("/escalations/{query_id}/resolve")
async def resolve_escalation(query_id: str, req: ResolveEscalationRequest):
    """Mark an escalated query as resolved."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """UPDATE audit_logs
               SET escalation_status = 'RESOLVED',
                   resolved_at = NOW(),
                   escalation_resolution = %s
               WHERE id = %s""",
            (req.resolution or "Resolved", query_id),
        )
        conn.commit()
    finally:
        release_db(conn)

    return {"status": "RESOLVED", "query_id": query_id}


@app.get("/sessions")
async def list_sessions(user_id: str):
    """Return every chat session belonging to a user, most recently updated first."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """SELECT id, title, messages, updated_at
               FROM chat_sessions WHERE user_id = %s
               ORDER BY updated_at DESC""",
            (user_id,),
        )
        rows = cur.fetchall()
        return {
            "sessions": [
                {
                    "id": str(row[0]),
                    "title": row[1],
                    "messages": row[2],
                    "updatedAt": int(row[3].timestamp() * 1000) if row[3] else None,
                }
                for row in rows
            ]
        }
    finally:
        release_db(conn)


@app.put("/sessions/{session_id}")
async def upsert_session(session_id: str, req: ChatSessionUpsert):
    """Create a session or overwrite it if it already exists and is owned by this user."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO chat_sessions (id, user_id, username, title, messages, updated_at)
               VALUES (%s, %s, %s, %s, %s, NOW())
               ON CONFLICT (id) DO UPDATE SET
                   title = EXCLUDED.title,
                   messages = EXCLUDED.messages,
                   updated_at = NOW()
               WHERE chat_sessions.user_id = EXCLUDED.user_id
               RETURNING id""",
            (session_id, req.user_id, req.username, req.title, json.dumps(req.messages or [])),
        )
        row = cur.fetchone()
        conn.commit()
        if not row:
            raise HTTPException(status_code=403, detail="Session belongs to another user")
    finally:
        release_db(conn)

    return {"status": "saved", "id": session_id}


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str, user_id: str):
    """Delete a session owned by this user."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            "DELETE FROM chat_sessions WHERE id = %s AND user_id = %s RETURNING id",
            (session_id, user_id),
        )
        row = cur.fetchone()
        conn.commit()
        if not row:
            raise HTTPException(status_code=404, detail="Session not found")
    finally:
        release_db(conn)

    return {"status": "deleted", "id": session_id}


@app.get("/logs/export")
async def export_logs(tenant_id: Optional[str] = None):
    """Export the audit trail as CSV (optionally scoped to a tenant)."""
    conn = get_db()
    try:
        cur = conn.cursor()
        if tenant_id:
            cur.execute(
                """SELECT id, user_id, username, query_text, response_text,
                          confidence_score, confidence_level, latency_ms, model_used,
                          escalation_status, created_at
                   FROM audit_logs WHERE COALESCE(tenant_id, 'default') = %s
                   ORDER BY created_at DESC""",
                (tenant_id,),
            )
        else:
            cur.execute(
                """SELECT id, user_id, username, query_text, response_text,
                          confidence_score, confidence_level, latency_ms, model_used,
                          escalation_status, created_at
                   FROM audit_logs ORDER BY created_at DESC"""
            )
        rows = cur.fetchall()
    finally:
        release_db(conn)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "id", "user_id", "username", "query_text", "response_text",
        "confidence_score", "confidence_level", "latency_ms", "model_used",
        "escalation_status", "created_at",
    ])
    for r in rows:
        writer.writerow([
            str(r[0]), r[1], r[2], r[3], (r[4] or "")[:2000],
            r[5], r[6], r[7], r[8], r[9],
            r[10].isoformat() if r[10] else "",
        ])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=audit_logs.csv"},
    )


@app.delete("/users/{user_id}/data")
async def purge_user_data(user_id: str):
    """Right-to-be-forgotten: delete a user's audit logs and chat sessions."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM audit_logs WHERE user_id = %s", (user_id,))
        audit_deleted = cur.rowcount
        cur.execute("DELETE FROM chat_sessions WHERE user_id = %s", (user_id,))
        sessions_deleted = cur.rowcount
        conn.commit()
    finally:
        release_db(conn)
    return {
        "status": "purged",
        "user_id": user_id,
        "audit_logs_deleted": audit_deleted,
        "chat_sessions_deleted": sessions_deleted,
    }
