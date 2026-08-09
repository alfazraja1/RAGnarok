"""RAGnarok Document Service — handles file upload to MinIO and metadata storage."""

import os
import uuid
from typing import Optional
from datetime import datetime, timedelta, timezone
from io import BytesIO

import json
import psycopg2
import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Response
from minio import Minio

app = FastAPI(title="RAGnarok Document Service", version="1.0.0")

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin123")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "ragnarok-documents")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://ragnarok:ragnarok_secret@localhost:5432/ragnarok")


def get_minio_client():
    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False,
    )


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


@app.on_event("startup")
async def startup():
    """Ensure the tenant_id column exists (multi-tenant isolation) on existing volumes."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(255) DEFAULT 'default'")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_documents_tenant_id ON documents(tenant_id)")
        # ─── Data governance columns ───
        cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS version INTEGER DEFAULT 1")
        cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS classification VARCHAR(50) DEFAULT 'internal'")
        cur.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS expires_at TIMESTAMP WITH TIME ZONE")
        conn.commit()
    finally:
        release_db(conn)


def get_media_type(file_type: str) -> str:
    return {
        "pdf": "application/pdf",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "doc": "application/msword",
        "txt": "text/plain; charset=utf-8",
        "url": "text/plain; charset=utf-8",
    }.get(file_type, "application/octet-stream")


def content_disposition(filename: str) -> str:
    safe_filename = filename.replace("\\", "_").replace('"', '\\"')
    return f'inline; filename="{safe_filename}"'


class URLIngestInput(BaseModel):
    url: str
    uploaded_by: str = "anonymous"
    department: str = "general"
    access_level: str = "basic"
    tenant_id: str = "default"
    classification: str = "internal"
    retention_days: Optional[int] = None


def _expiry_from_retention(retention_days: Optional[int]):
    """Compute an expires_at timestamp from a retention period in days."""
    if retention_days is None:
        return None
    return datetime.now(timezone.utc) + timedelta(days=max(0, retention_days))


def clean_html(html_content: str) -> tuple[str, str]:
    soup = BeautifulSoup(html_content, "html.parser")
    title = "Webpage"
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    
    # Remove script and style elements
    for element in soup(["script", "style", "nav", "footer", "header", "noscript", "iframe"]):
        element.decompose()
        
    text = soup.get_text(separator="\n")
    lines = (line.strip() for line in text.splitlines())
    chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
    text_content = "\n".join(chunk for chunk in chunks if chunk)
    return title, text_content


def sanitize_filename(name: str) -> str:
    sanitized = "".join(c for c in name if c.isalnum() or c in (" ", "-", "_")).strip()
    sanitized = sanitized.replace(" ", "_")[:100]
    return sanitized or "webpage"


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "document-service"}


@app.post("/url")
async def ingest_url(req: URLIngestInput):
    """Fetch URL content, clean it, upload to MinIO, and store metadata in PostgreSQL."""
    try:
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            resp = await client.get(req.url, headers=headers)
            if resp.status_code != 200:
                raise HTTPException(status_code=400, detail=f"Failed to fetch URL: HTTP {resp.status_code}")
            html = resp.text
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error fetching URL: {str(e)}")

    title, text_content = clean_html(html)
    safe_title = sanitize_filename(title)
    filename = f"{safe_title}.txt"
    content_bytes = text_content.encode("utf-8")
    file_size = len(content_bytes)

    doc_id = str(uuid.uuid4())
    minio_path = f"documents/{doc_id}/{filename}"

    # Upload to MinIO
    client = get_minio_client()
    if not client.bucket_exists(MINIO_BUCKET):
        client.make_bucket(MINIO_BUCKET)

    client.put_object(
        MINIO_BUCKET,
        minio_path,
        BytesIO(content_bytes),
        length=file_size,
        content_type="text/plain; charset=utf-8",
    )

    # Store metadata in PostgreSQL
    metadata_json = json.dumps({"source_url": req.url})
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO documents (id, filename, file_type, file_size, minio_path,
               uploaded_by, department, access_level, status, metadata, tenant_id,
               classification, expires_at)
               VALUES (%s, %s, 'url', %s, %s, %s, %s, %s, 'uploaded', %s, %s, %s, %s)""",
            (doc_id, filename, file_size, minio_path,
             req.uploaded_by, req.department, req.access_level, metadata_json, req.tenant_id,
             req.classification, _expiry_from_retention(req.retention_days)),
        )
        conn.commit()
    finally:
        release_db(conn)

    return {
        "document_id": doc_id,
        "filename": filename,
        "file_size": file_size,
        "minio_path": minio_path,
        "status": "uploaded",
    }


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    uploaded_by: str = Form("anonymous"),
    department: str = Form("general"),
    access_level: str = Form("basic"),
    tenant_id: str = Form("default"),
    classification: str = Form("internal"),
    retention_days: Optional[int] = Form(None),
):
    """Upload a document to MinIO and store metadata in PostgreSQL."""
    doc_id = str(uuid.uuid4())
    filename = file.filename or "unknown"
    file_ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "bin"

    if file_ext not in ("pdf", "docx", "doc", "txt"):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_ext}")

    content = await file.read()
    file_size = len(content)
    minio_path = f"documents/{doc_id}/{filename}"

    # Upload to MinIO
    client = get_minio_client()
    if not client.bucket_exists(MINIO_BUCKET):
        client.make_bucket(MINIO_BUCKET)

    client.put_object(
        MINIO_BUCKET,
        minio_path,
        BytesIO(content),
        length=file_size,
        content_type=file.content_type or "application/octet-stream",
    )

    # Store metadata in PostgreSQL
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO documents (id, filename, file_type, file_size, minio_path,
               uploaded_by, department, access_level, status, tenant_id,
               classification, expires_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'uploaded', %s, %s, %s)""",
            (doc_id, filename, file_ext, file_size, minio_path,
             uploaded_by, department, access_level, tenant_id,
             classification, _expiry_from_retention(retention_days)),
        )
        conn.commit()
    finally:
        release_db(conn)

    return {
        "document_id": doc_id,
        "filename": filename,
        "file_size": file_size,
        "minio_path": minio_path,
        "status": "uploaded",
    }


@app.get("/documents")
async def list_documents(tenant_id: Optional[str] = None):
    """List documents, optionally scoped to a tenant."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cols = """id, filename, file_type, file_size, status, department,
                  access_level, uploaded_by, chunk_count, created_at,
                  COALESCE(version, 1), COALESCE(classification, 'internal'), expires_at"""
        if tenant_id:
            cur.execute(
                f"""SELECT {cols} FROM documents WHERE COALESCE(tenant_id, 'default') = %s
                    ORDER BY created_at DESC""",
                (tenant_id,),
            )
        else:
            cur.execute(f"SELECT {cols} FROM documents ORDER BY created_at DESC")
        rows = cur.fetchall()
        now = datetime.now(timezone.utc)
        documents = []
        for row in rows:
            expires_at = row[12]
            expired = bool(expires_at and expires_at < now)
            documents.append({
                "id": str(row[0]),
                "filename": row[1],
                "file_type": row[2],
                "file_size": row[3],
                "status": row[4],
                "department": row[5],
                "access_level": row[6],
                "uploaded_by": row[7],
                "chunk_count": row[8],
                "created_at": row[9].isoformat() if row[9] else None,
                "version": row[10],
                "classification": row[11],
                "expires_at": expires_at.isoformat() if expires_at else None,
                "expired": expired,
            })
        return {"documents": documents}
    finally:
        release_db(conn)


@app.get("/documents/{document_id}/download")
async def download_document(document_id: str):
    """Return the original uploaded document bytes."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("SELECT minio_path, filename, file_type, metadata FROM documents WHERE id = %s", (document_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        minio_path, filename, file_type, metadata = row
    finally:
        release_db(conn)

    client = get_minio_client()
    response = client.get_object(MINIO_BUCKET, minio_path)
    try:
        content = response.read()
    finally:
        response.close()
        response.release_conn()

    headers = {"Content-Disposition": content_disposition(filename)}
    if metadata:
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except:
                metadata = {}
        if isinstance(metadata, dict) and "source_url" in metadata:
            headers["X-Source-URL"] = metadata["source_url"]

    return Response(
        content=content,
        media_type=get_media_type(file_type),
        headers=headers,
    )


@app.get("/documents/{document_id}/meta")
async def get_document_meta(document_id: str):
    """Return a document's metadata (used to re-index it)."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            """SELECT id, filename, file_type, minio_path, department, access_level, status,
                      COALESCE(tenant_id, 'default'), COALESCE(version, 1),
                      COALESCE(classification, 'internal'), expires_at
               FROM documents WHERE id = %s""",
            (document_id,),
        )
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        return {
            "document_id": str(row[0]),
            "filename": row[1],
            "file_type": row[2],
            "minio_path": row[3],
            "department": row[4],
            "access_level": row[5],
            "status": row[6],
            "tenant_id": row[7],
            "version": row[8],
            "classification": row[9],
            "expires_at": row[10].isoformat() if row[10] else None,
        }
    finally:
        release_db(conn)


@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """Delete a document: remove its PostgreSQL row (chunks cascade) and MinIO object."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("SELECT minio_path FROM documents WHERE id = %s", (document_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        minio_path = row[0]
        # chunks are removed automatically via ON DELETE CASCADE
        cur.execute("DELETE FROM documents WHERE id = %s", (document_id,))
        conn.commit()
    finally:
        release_db(conn)

    # Best-effort removal of the stored object; DB is already consistent.
    try:
        client = get_minio_client()
        client.remove_object(MINIO_BUCKET, minio_path)
    except Exception as e:
        print(f"MinIO delete failed for {minio_path}: {e}")

    return {"status": "deleted", "document_id": document_id}


@app.post("/documents/{document_id}/bump-version")
async def bump_version(document_id: str):
    """Increment a document's version (called after a successful re-index)."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            "UPDATE documents SET version = COALESCE(version, 1) + 1, updated_at = NOW() "
            "WHERE id = %s RETURNING version",
            (document_id,),
        )
        row = cur.fetchone()
        conn.commit()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"status": "ok", "document_id": document_id, "version": row[0]}
    finally:
        release_db(conn)


@app.post("/governance/mark-expired")
async def mark_expired():
    """Mark documents whose retention has lapsed as 'expired'. Returns the
    affected document ids so the caller can purge their vectors."""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            "UPDATE documents SET status = 'expired' "
            "WHERE expires_at IS NOT NULL AND expires_at < NOW() AND status <> 'expired' "
            "RETURNING id"
        )
        ids = [str(r[0]) for r in cur.fetchall()]
        conn.commit()
        return {"expired_document_ids": ids, "count": len(ids)}
    finally:
        release_db(conn)
