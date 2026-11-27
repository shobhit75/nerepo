"""Search PubMed through NCBI E-utilities."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from ingestion.arxiv_loader import Paper

logger = logging.getLogger(__name__)
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_NCBI_REQUEST_LOCK = threading.Lock()
_NCBI_LAST_REQUEST_AT: float | None = None


class PubMedSearchError(RuntimeError):
    """Raised when an E-utilities request cannot be completed or parsed."""


def _request(url: str) -> bytes:
    global _NCBI_LAST_REQUEST_AT
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "AutonomousScientificDiscoveryAgent/1.0 (contact via NCBI email setting)"
        },
    )
    try:
        with _NCBI_REQUEST_LOCK:
            if _NCBI_LAST_REQUEST_AT is not None:
                wait = (1 / 3) - (time.monotonic() - _NCBI_LAST_REQUEST_AT)
                if wait > 0:
                    time.sleep(wait)
            _NCBI_LAST_REQUEST_AT = time.monotonic()
            with urllib.request.urlopen(request, timeout=25) as response:
                data = response.read()
            return data
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PubMedSearchError(f"NCBI request failed: {exc}") from exc


def _eutils_params(**params: str | int) -> str:
    values: dict[str, str] = {
        "tool": "autonomous_scientific_discovery_agent",
        "email": os.getenv("NCBI_EMAIL", ""),
    }
    values.update({key: str(value) for key, value in params.items()})
    return urllib.parse.urlencode({key: value for key, value in values.items() if value})


def _text(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return " ".join("".join(node.itertext()).split())


def _record_to_paper(record: ET.Element) -> Paper | None:
    article = record.find("MedlineCitation/Article")
    citation = record.find("MedlineCitation")
    if article is None or citation is None:
        return None

    pmid = _text(citation.find("PMID"))
    title = _text(article.find("ArticleTitle"))
    abstract = " ".join(
        text for text in (_text(item) for item in article.findall("Abstract/AbstractText")) if text
    )
    authors: list[str] = []
    for author in article.findall("AuthorList/Author"):
        collective = _text(author.find("CollectiveName"))
        name = " ".join(
            value
            for value in (_text(author.find("ForeName")), _text(author.find("LastName")))
            if value
        )
        value = collective or name
        if value:
            authors.append(value)

    published = _text(article.find("Journal/JournalIssue/PubDate/Year"))
    if not published:
        published = _text(article.find("Journal/JournalIssue/PubDate/MedlineDate"))
    if not published:
        published = _text(article.find("ArticleDate/Year"))
    journal = _text(article.find("Journal/Title"))
    doi = next(
        (
            _text(article_id)
            for article_id in record.findall("PubmedData/ArticleIdList/ArticleId")
            if article_id.get("IdType") == "doi"
        ),
        "",
    )
    if not (pmid and title):
        return None
    return Paper(
        source="pubmed",
        title=title,
        authors=authors,
        published=published,
        abstract=abstract,
        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        category=journal,
        pubmed_id=pmid,
        doi=doi,
    )


def search_pubmed(query: str, max_results: int = 5) -> list[Paper]:
    """Search PubMed, then fetch normalized article records for matching PMIDs."""
    query = query.strip()
    if not query:
        raise ValueError("Enter a PubMed search query.")
    if not 1 <= max_results <= 100:
        raise ValueError("max_results must be between 1 and 100.")

    search_params = _eutils_params(
        db="pubmed",
        term=query,
        retmode="json",
        retmax=max_results,
    )
    search_url = f"{EUTILS_BASE}/esearch.fcgi?{search_params}"
    try:
        search_data = json.loads(_request(search_url))
        ids = search_data.get("esearchresult", {}).get("idlist", [])
    except (json.JSONDecodeError, TypeError, AttributeError) as exc:
        raise PubMedSearchError(f"Could not parse PubMed search response: {exc}") from exc
    if not ids:
        return []

    fetch_url = (
        f"{EUTILS_BASE}/efetch.fcgi?{_eutils_params(db='pubmed', id=','.join(ids), retmode='xml')}"
    )
    try:
        root = ET.fromstring(_request(fetch_url))
    except ET.ParseError as exc:
        raise PubMedSearchError(f"Could not parse PubMed article records: {exc}") from exc
    papers = [
        paper
        for record in root.findall("PubmedArticle")
        if (paper := _record_to_paper(record)) is not None
    ]
    logger.info("PubMed returned %d records for %r", len(papers), query)
    return papers


__all__ = ["PubMedSearchError", "search_pubmed"]
