"""Streamlit front end for the FastAPI research service."""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

import requests
import streamlit as st

# Streamlit adds the entrypoint directory (ui/) to sys.path. Add the repository
# root as well so the sibling application packages are importable on Cloud.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

API_BASE_URL = os.getenv("API_BASE_URL", "").rstrip("/")
if not API_BASE_URL:
    # Community Cloud runs Streamlit only, so keep its vector database local.
    os.environ.setdefault("CHROMA_PATH", ".streamlit/chroma_db")
    from research_agent.vector_store import get_vector_store
    from research_agent.workflow import run_research

st.set_page_config(page_title="Research Discovery", page_icon="🔬", layout="wide")
st.title("Scientific Literature Discovery")
st.caption("Search arXiv and PubMed, archive the results in ChromaDB, and find related evidence.")

with st.form("research_search"):
    query = st.text_input(
        "Research question or keywords", placeholder="e.g. graph neural networks for drug discovery"
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        limit = st.number_input("Results per source", min_value=1, max_value=100, value=5)
    with col2:
        sort_by = st.selectbox(
            "arXiv ordering", ["relevance", "submitted_date", "last_updated_date"]
        )
    with col3:
        sources = [
            source
            for source, selected in (
                ("arxiv", st.checkbox("Search arXiv", value=True)),
                ("pubmed", st.checkbox("Search PubMed", value=True)),
            )
            if selected
        ]
    category_text = st.text_input(
        "arXiv categories (optional, comma separated)", placeholder="cs.LG, stat.ML"
    )
    date_col1, date_col2 = st.columns(2)
    with date_col1:
        date_from = st.date_input("Submitted from (optional)", value=None, max_value=date.today())
    with date_col2:
        date_to = st.date_input("Submitted through (optional)", value=None, max_value=date.today())
    submitted = st.form_submit_button("Search literature", type="primary")


def _markdown(result: dict) -> str:
    lines = [f"# Research scan: {result['query']}", ""]
    for index, paper in enumerate(result["papers"], 1):
        lines.extend(
            [
                f"## {index}. {paper['title']}",
                "",
                f"- Source: {paper['source']}",
                f"- Published: {paper['published'] or 'Unknown'}",
                f"- Authors: {', '.join(paper['authors']) or 'Unknown'}",
                f"- Link: {paper['url']}",
                f"- arXiv ID: {paper['arxiv_id'] or 'N/A'}",
                f"- PubMed ID: {paper['pubmed_id'] or 'N/A'}",
                f"- DOI: {paper['doi'] or 'N/A'}",
                "",
                paper["abstract"],
                "",
            ]
        )
    return "\n".join(lines)


if submitted:
    if not query.strip():
        st.warning("Enter a research question or search term first.")
    elif not sources:
        st.warning("Select arXiv, PubMed, or both.")
    else:
        payload = {
            "query": query.strip(),
            "limit": int(limit),
            "sources": sources,
            "sort_by": sort_by,
            "categories": [value.strip() for value in category_text.split(",") if value.strip()],
            "date_from": date_from.isoformat() if date_from else None,
            "date_to": date_to.isoformat() if date_to else None,
        }
        with st.spinner("Searching sources and indexing evidence..."):
            try:
                if API_BASE_URL:
                    response = requests.post(f"{API_BASE_URL}/search", json=payload, timeout=180)
                    response.raise_for_status()
                    result = response.json()
                else:
                    state = run_research(**payload)
                    result = {
                        "query": payload["query"],
                        "papers": [paper.to_dict() for paper in state.get("papers", [])],
                        "related_papers": state.get("related_papers", []),
                        "indexed_count": state.get("indexed_count", 0),
                        "warnings": [
                            state[key]
                            for key in (
                                "arxiv_warning",
                                "pubmed_warning",
                                "storage_warning",
                                "retrieval_warning",
                            )
                            if state.get(key)
                        ],
                    }
            except Exception as exc:
                detail = (
                    exc.response.text
                    if isinstance(exc, requests.HTTPError) and exc.response is not None
                    else str(exc)
                )
                st.error(f"Research API request failed: {detail}")
            else:
                papers = result.get("papers", [])
                st.success(f"Found {len(papers)} papers; indexed {result.get('indexed_count', 0)}.")
                for warning in result.get("warnings", []):
                    st.warning(warning)
                if not papers:
                    st.info(
                        "No papers matched this search. Try broader keywords or another source."
                    )
                for paper in papers:
                    label = " · ".join(
                        [paper["title"], paper["source"], paper["published"] or "date unknown"]
                    )
                    with st.expander(label):
                        st.write(paper["abstract"] or "No abstract provided.")
                        st.caption(", ".join(paper["authors"]) or "Authors unavailable")
                        st.markdown(f"[Open paper]({paper['url']})")
                        if paper.get("doi"):
                            st.caption(f"DOI: {paper['doi']}")
                related = result.get("related_papers", [])
                if related:
                    st.subheader("Related evidence from ChromaDB")
                    for item in related:
                        metadata = item.get("metadata", {})
                        title = metadata.get("title", item.get("id", "Archived paper"))
                        source = metadata.get("source", "unknown source")
                        url = metadata.get("url", "")
                        st.markdown(f"- **{title}** ({source}) — {url}")
                if papers:
                    st.download_button(
                        "Download evidence report",
                        data=_markdown(result),
                        file_name="research-scan.md",
                        mime="text/markdown",
                    )

with st.sidebar:
    st.subheader("Service status")
    if API_BASE_URL:
        st.caption(f"API: {API_BASE_URL}")
        try:
            status = requests.get(f"{API_BASE_URL}/health", timeout=3).json()
            if status.get("status") == "ok":
                st.success("API and ChromaDB connected")
            else:
                st.warning(f"API available; ChromaDB status: {status.get('chromadb', 'unknown')}")
        except requests.RequestException:
            st.error("Research API is not reachable")
    else:
        st.caption("Workflow runs in this Streamlit app")
        try:
            get_vector_store().health()
            st.success("ChromaDB connected")
        except Exception as exc:
            st.error(f"ChromaDB is not available: {exc}")
