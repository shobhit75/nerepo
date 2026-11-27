"""FastAPI endpoints for literature search and related-paper retrieval."""

from __future__ import annotations

import logging
from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from research_agent.vector_store import get_vector_store
from research_agent.workflow import run_research

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Autonomous Scientific Discovery Agent",
    version="0.2.0",
    description="Search arXiv and PubMed, index evidence in ChromaDB, and retrieve related papers.",
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    limit: int = Field(default=5, ge=1, le=100)
    sources: list[Literal["arxiv", "pubmed"]] = Field(default_factory=lambda: ["arxiv", "pubmed"])
    sort_by: Literal["relevance", "submitted_date", "last_updated_date"] = "relevance"
    categories: list[str] = Field(default_factory=list, max_length=20)
    date_from: date | None = None
    date_to: date | None = None


@app.get("/health")
def health() -> dict:
    try:
        get_vector_store().health()
        return {"status": "ok", "chromadb": "connected"}
    except Exception as exc:
        return {"status": "degraded", "chromadb": str(exc)}


@app.post("/search")
def search(request: SearchRequest) -> dict:
    if not request.sources:
        raise HTTPException(status_code=422, detail="Select at least one source.")
    try:
        state = run_research(
            query=request.query,
            limit=request.limit,
            sources=request.sources,
            sort_by=request.sort_by,
            categories=request.categories,
            date_from=request.date_from.isoformat() if request.date_from else None,
            date_to=request.date_to.isoformat() if request.date_to else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logging.exception("Research workflow failed")
        raise HTTPException(
            status_code=502, detail="Research workflow could not complete."
        ) from exc

    warnings = [
        state[key]
        for key in ("arxiv_warning", "pubmed_warning", "storage_warning", "retrieval_warning")
        if state.get(key)
    ]
    papers = [paper.to_dict() for paper in state.get("papers", [])]
    return {
        "query": request.query,
        "papers": papers,
        "related_papers": state.get("related_papers", []),
        "indexed_count": state.get("indexed_count", 0),
        "warnings": warnings,
    }
