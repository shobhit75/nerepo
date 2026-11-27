"""LangGraph workflow for multi-source literature retrieval and RAG indexing."""

from __future__ import annotations

import logging
from typing import TypedDict

from ingestion.arxiv_loader import Paper, search_papers
from ingestion.pubmed_loader import PubMedSearchError, search_pubmed
from langgraph.graph import END, START, StateGraph

from research_agent.vector_store import get_vector_store

logger = logging.getLogger(__name__)


class ResearchState(TypedDict, total=False):
    query: str
    limit: int
    sources: list[str]
    sort_by: str
    categories: list[str]
    date_from: str | None
    date_to: str | None
    arxiv_papers: list[Paper]
    pubmed_papers: list[Paper]
    arxiv_warning: str
    pubmed_warning: str
    papers: list[Paper]
    indexed_count: int
    storage_warning: str
    related_papers: list[dict]
    retrieval_warning: str


def _fetch_arxiv(state: ResearchState) -> dict:
    if "arxiv" not in state.get("sources", []):
        return {"arxiv_papers": []}
    papers = search_papers(
        state["query"],
        max_results=state["limit"],
        sort_by=state.get("sort_by", "relevance"),
        categories=state.get("categories"),
        date_from=state.get("date_from"),
        date_to=state.get("date_to"),
    )
    return {"arxiv_papers": papers}


def _fetch_pubmed(state: ResearchState) -> dict:
    if "pubmed" not in state.get("sources", []):
        return {"pubmed_papers": []}
    try:
        return {"pubmed_papers": search_pubmed(state["query"], state["limit"])}
    except (PubMedSearchError, ValueError) as exc:
        logger.warning("PubMed retrieval failed for %r: %s", state["query"], exc)
        return {"pubmed_papers": [], "pubmed_warning": str(exc)}


def _merge_and_index(state: ResearchState) -> dict:
    papers: list[Paper] = []
    seen: set[str] = set()
    for paper in [*state.get("arxiv_papers", []), *state.get("pubmed_papers", [])]:
        # Prefer DOI for cross-source deduplication, then each database's stable ID.
        key = (paper.doi or paper.stable_id).strip().lower()
        if key and key not in seen:
            seen.add(key)
            papers.append(paper)

    try:
        indexed_count = get_vector_store().upsert_papers(papers)
        return {"papers": papers, "indexed_count": indexed_count}
    except Exception as exc:
        logger.exception("Could not index papers in ChromaDB")
        return {"papers": papers, "indexed_count": 0, "storage_warning": str(exc)}


def _retrieve_context(state: ResearchState) -> dict:
    try:
        related = get_vector_store().search(state["query"], state.get("limit", 5))
        return {"related_papers": related}
    except Exception as exc:
        logger.exception("Could not retrieve related papers from ChromaDB")
        return {"related_papers": [], "retrieval_warning": str(exc)}


def _build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("fetch_arxiv", _fetch_arxiv)
    graph.add_node("fetch_pubmed", _fetch_pubmed)
    graph.add_node("merge_and_index", _merge_and_index)
    graph.add_node("retrieve_context", _retrieve_context)
    graph.add_edge(START, "fetch_arxiv")
    graph.add_edge(START, "fetch_pubmed")
    graph.add_edge(["fetch_arxiv", "fetch_pubmed"], "merge_and_index")
    graph.add_edge("merge_and_index", "retrieve_context")
    graph.add_edge("retrieve_context", END)
    return graph.compile()


research_graph = _build_graph()


def run_research(
    query: str,
    limit: int = 5,
    sources: list[str] | None = None,
    sort_by: str = "relevance",
    categories: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> ResearchState:
    """Run parallel source search, deduplicate, index, and retrieve related papers."""
    return research_graph.invoke(
        {
            "query": query,
            "limit": limit,
            "sources": sources or ["arxiv", "pubmed"],
            "sort_by": sort_by,
            "categories": categories or [],
            "date_from": date_from,
            "date_to": date_to,
        }
    )
