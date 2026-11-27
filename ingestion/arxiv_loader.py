"""Rate-limited arXiv search with structured records for retrieval workflows."""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Literal

import arxiv
import requests

logger = logging.getLogger(__name__)

# Keep one client for the process so its built-in 3-second delay is shared by
# every request made by the CLI, API, Streamlit backend, and LangGraph nodes.
_ARXIV_CLIENT = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=3)
_ARXIV_SEARCH_LOCK = threading.Lock()


@dataclass(slots=True)
class Paper:
    """Normalized research record shared by source loaders and RAG components."""

    source: Literal["arxiv", "pubmed", "local"]
    title: str
    authors: list[str]
    published: str
    abstract: str
    url: str
    pdf_url: str = ""
    category: str = ""
    arxiv_id: str = ""
    pubmed_id: str = ""
    doi: str = ""

    @property
    def stable_id(self) -> str:
        """Return a source-qualified ID suitable for ChromaDB document keys."""
        if self.arxiv_id:
            return f"arxiv:{self.arxiv_id}"
        if self.pubmed_id:
            return f"pubmed:{self.pubmed_id}"
        return f"{self.source}:{self.doi or self.url}"

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation including the stable ID."""
        return {**asdict(self), "id": self.stable_id}


_SORT_OPTIONS = {
    "relevance": arxiv.SortCriterion.Relevance,
    "submitteddate": arxiv.SortCriterion.SubmittedDate,
    "submitted_date": arxiv.SortCriterion.SubmittedDate,
    "lastupdateddate": arxiv.SortCriterion.LastUpdatedDate,
    "last_updated_date": arxiv.SortCriterion.LastUpdatedDate,
}


def _iso_date(value: str | date | datetime | None, *, end: bool) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value.date()
    elif isinstance(value, date):
        parsed = value
    else:
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"Invalid date {value!r}; use YYYY-MM-DD.") from exc
    return parsed.strftime("%Y%m%d") + ("2359" if end else "0000")


def _build_query(
    query: str,
    categories: list[str] | None,
    date_from: str | date | datetime | None,
    date_to: str | date | datetime | None,
) -> str:
    clauses = [f"({query.strip()})"] if query.strip() else []
    clean_categories = [category.strip() for category in categories or [] if category.strip()]
    if any(
        not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*\.[A-Za-z0-9-]+", item) for item in clean_categories
    ):
        raise ValueError("Categories must use arXiv IDs such as cs.LG or stat.ML.")
    if clean_categories:
        clauses.append("(" + " OR ".join(f"cat:{item}" for item in clean_categories) + ")")

    start = _iso_date(date_from, end=False)
    finish = _iso_date(date_to, end=True)
    if start or finish:
        start_date = date.fromisoformat(str(date_from)[:10]) if date_from else date(1991, 1, 1)
        end_date = date.fromisoformat(str(date_to)[:10]) if date_to else date.today()
        if start_date > end_date:
            raise ValueError("date_from must be on or before date_to.")
        lower_bound = start or "199101010000"
        upper_bound = finish or end_date.strftime("%Y%m%d") + "2359"
        clauses.append(f"submittedDate:[{lower_bound} TO {upper_bound}]")
    return " AND ".join(clauses)


def _normalize_sort(sort_by: str | arxiv.SortCriterion) -> arxiv.SortCriterion:
    if isinstance(sort_by, arxiv.SortCriterion):
        return sort_by
    key = sort_by.strip().lower().replace(" ", "")
    try:
        return _SORT_OPTIONS[key]
    except KeyError as exc:
        allowed = "relevance, submitted_date, last_updated_date"
        raise ValueError(f"sort_by must be one of: {allowed}.") from exc


def _normalize_order(sort_order: str | arxiv.SortOrder) -> arxiv.SortOrder:
    if isinstance(sort_order, arxiv.SortOrder):
        return sort_order
    try:
        return {
            "ascending": arxiv.SortOrder.Ascending,
            "descending": arxiv.SortOrder.Descending,
        }[sort_order.strip().lower()]
    except KeyError as exc:
        raise ValueError("sort_order must be 'ascending' or 'descending'.") from exc


def _to_paper(result: arxiv.Result) -> Paper:
    match = re.search(r"/abs/([^/?#]+)", result.entry_id)
    arxiv_id = re.sub(r"v\d+$", "", match.group(1)) if match else ""
    published = result.published.date().isoformat() if result.published else ""
    return Paper(
        source="arxiv",
        title=" ".join((result.title or "").split()),
        authors=[author.name for author in result.authors],
        published=published,
        abstract=" ".join((result.summary or "").split()),
        url=result.entry_id,
        pdf_url=result.pdf_url or "",
        category=result.primary_category or "",
        arxiv_id=arxiv_id,
        doi=result.doi or "",
    )


def search_papers(
    query: str,
    max_results: int = 5,
    sort_by: str | arxiv.SortCriterion = "relevance",
    sort_order: str | arxiv.SortOrder = "descending",
    categories: list[str] | None = None,
    date_from: str | date | datetime | None = None,
    date_to: str | date | datetime | None = None,
) -> list[Paper]:
    """Search arXiv and return normalized papers.

    ``query`` accepts arXiv query syntax, including field/category filters.
    The optional categories and date bounds are combined with that query.
    Network/API failures are logged and return an empty list.
    """
    if not 1 <= max_results <= 100:
        raise ValueError("max_results must be between 1 and 100.")
    full_query = _build_query(query, categories, date_from, date_to)
    if not full_query:
        raise ValueError("A non-empty search query or category is required.")
    search = arxiv.Search(
        query=full_query,
        max_results=max_results,
        sort_by=_normalize_sort(sort_by),
        sort_order=_normalize_order(sort_order),
    )
    try:
        # arxiv.Client tracks its last request timestamp internally. The lock
        # keeps that shared delay correct when API requests arrive concurrently.
        with _ARXIV_SEARCH_LOCK:
            return [_to_paper(result) for result in _ARXIV_CLIENT.results(search)]
    except (arxiv.ArxivError, arxiv.UnexpectedEmptyPageError, requests.RequestException) as exc:
        logger.warning("arXiv search failed for %r: %s", full_query, exc)
        return []
    except (TimeoutError, OSError) as exc:
        logger.warning("Network error during arXiv search for %r: %s", full_query, exc)
        return []


__all__ = ["Paper", "search_papers"]
