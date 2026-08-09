"""RAGnarok Citation Engine — generates inline citations with source document references."""

import re
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="RAGnarok Citation Service", version="1.0.0")


class CiteRequest(BaseModel):
    answer: str
    chunks: list[dict]


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "citation-service"}


@app.post("/cite")
async def generate_citations(req: CiteRequest):
    """Generate citation metadata from the answer and source chunks."""
    citations = []
    cited_answer = req.answer

    # A refusal / "not in the documents" answer should not list any sources.
    if "do not contain this information" in req.answer.lower():
        return {"cited_answer": req.answer, "citations": [], "citation_count": 0, "used_count": 0}

    # Extract citation references the model actually used — accept both "[1]"
    # and "[Source 1]" forms. Only indices that map to a real chunk count.
    referenced_indices = {int(n) for n in re.findall(r'\[(?:source\s*)?(\d+)\]', req.answer, flags=re.IGNORECASE)}
    valid_used = {i for i in referenced_indices if 1 <= i <= len(req.chunks)}

    for i, chunk in enumerate(req.chunks):
        idx = i + 1
        citation = {
            "index": idx,
            "document_id": chunk.get("document_id", ""),
            "doc_title": chunk.get("filename") or f"Document {chunk.get('document_id', 'unknown')[:8]}",
            "section": chunk.get("section", ""),
            "page": chunk.get("page_number", 1),
            "chunk_index": chunk.get("chunk_index", 0),
            "relevance_score": chunk.get("relevance_score", 0.0),
            "snippet": chunk.get("chunk_text", "")[:200],
            # True when the generated answer explicitly references this source.
            "used": idx in valid_used,
        }
        citations.append(citation)

    # If the LLM didn't cite anything usable, append a source list so the
    # answer is still traceable to its context.
    if not valid_used and req.chunks:
        source_refs = " ".join(f"[{i+1}]" for i in range(len(req.chunks)))
        cited_answer = f"{req.answer}\n\nSources: {source_refs}"

    return {
        "cited_answer": cited_answer,
        "citations": citations,
        "citation_count": len(citations),
        "used_count": len(valid_used),
    }
