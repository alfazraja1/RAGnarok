"""RAGnarok Retrieval Service — semantic search over Qdrant with RBAC filtering."""

import os
import asyncio
import logging
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

app = FastAPI(title="RAGnarok Retrieval Service", version="1.0.0")
logger = logging.getLogger(__name__)

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "enterprise_knowledge")
# Minimum cosine similarity a chunk must have with the query to be treated as a
# real match. Below this the chunk is discarded so irrelevant context is never
# forced into the answer; if nothing clears the bar the query returns no chunks.
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.3"))
MODEL_NAME = "BAAI/bge-small-en-v1.5"
# BGE retrieval models expect this instruction prepended to the *query* only
# (passages are embedded as-is). It measurably improves retrieval relevance.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# RBAC access hierarchy
ACCESS_HIERARCHY = {
    "basic": 1,
    "standard": 2,
    "elevated": 3,
    "extended": 4,
    "full": 5,
    "admin": 5,
    "user": 2,
}

model: Optional[SentenceTransformer] = None
qdrant: Optional[QdrantClient] = None


@app.on_event("startup")
async def startup():
    global model, qdrant
    logger.info(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 5
    access_level: str = "basic"
    tenant_id: Optional[str] = None
    filters: Optional[dict] = None


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "retrieval-service"}


@app.post("/retrieve")
async def retrieve(req: RetrieveRequest):
    """Embed query and search Qdrant for relevant chunks."""
    # Generate query embedding (off the event loop — encode is CPU-bound/blocking)
    embedding_arr = await asyncio.to_thread(
        model.encode, QUERY_INSTRUCTION + req.query, normalize_embeddings=True
    )
    query_embedding = embedding_arr.tolist()

    # Search Qdrant (sync client → run in a thread so it doesn't block the loop)
    try:
        results = await asyncio.to_thread(
            qdrant.search,
            collection_name=COLLECTION_NAME,
            query_vector=query_embedding,
            limit=req.top_k * 2,  # Fetch more for RBAC filtering
        )
    except Exception as e:
        logger.error(f"Qdrant search failed: {e}")
        return {"chunks": [], "total_found": 0}

    # Optional metadata filters (e.g. restrict to a department)
    requested_department = None
    if req.filters and isinstance(req.filters, dict):
        requested_department = req.filters.get("department")

    # RBAC filtering — filter chunks based on access level
    user_level = ACCESS_HIERARCHY.get(req.access_level, 1)
    filtered_chunks = []
    for result in results:
        # Results are score-sorted (desc); once we drop below the relevance
        # floor nothing after it can match either, so stop.
        if result.score < RELEVANCE_THRESHOLD:
            break
        # Tenant isolation: only return chunks belonging to the caller's tenant.
        if req.tenant_id and result.payload.get("tenant_id", "default") != req.tenant_id:
            continue
        chunk_access = result.payload.get("access_level", "basic")
        chunk_level = ACCESS_HIERARCHY.get(chunk_access, 1)
        if user_level < chunk_level:
            continue
        if requested_department and result.payload.get("department") != requested_department:
            continue
        filtered_chunks.append({
            "id": str(result.id),
            "chunk_text": result.payload.get("chunk_text", ""),
            "document_id": result.payload.get("document_id", ""),
            "filename": result.payload.get("filename", ""),
            "chunk_index": result.payload.get("chunk_index", 0),
            "page_number": result.payload.get("page_number", 1),
            "section": result.payload.get("section", ""),
            "department": result.payload.get("department", "general"),
            "relevance_score": round(result.score, 4),
        })
        if len(filtered_chunks) >= req.top_k:
            break

    return {
        "chunks": filtered_chunks,
        "total_found": len(filtered_chunks),
        "query": req.query,
    }
