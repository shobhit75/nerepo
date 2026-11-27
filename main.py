"""Command-line interface for the LangGraph literature research workflow."""

from __future__ import annotations

import argparse
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

from ingestion.arxiv_loader import Paper
from research_agent.workflow import run_research

logger = logging.getLogger(__name__)


def search_local_archive(query: str) -> list[Paper]:
    """Return the manuscript bundled in this repository when it matches."""
    manuscript = Path(__file__).parent / "paperX_submission" / "manuscript.tex"
    if not manuscript.exists():
        return []
    source = manuscript.read_text(encoding="utf-8", errors="replace")
    title_match = re.search(r"\\title\{([^}]*)\}", source)
    author_match = re.search(r"\\author\{([^}]*)\}", source)
    date_match = re.search(r"\\date\{([^}]*)\}", source)
    abstract_match = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", source, re.S)
    if not (title_match and abstract_match):
        return []
    title = title_match.group(1).replace("\\--", "-").replace("--", "-")
    abstract = re.sub(r"\\(?:text\w*|emph)\{([^}]*)\}", r"\1", abstract_match.group(1))
    latex_symbols = {
        r"\beta": "beta",
        r"\pi": "pi",
        r"\leq": "<=",
        r"\geq": ">=",
        r"\Delta": "Delta",
        r"\times": "x",
        r"\,": " ",
    }
    for latex, plain in latex_symbols.items():
        abstract = abstract.replace(latex, plain)
    abstract = re.sub(r"\\[a-zA-Z]+", "", abstract).replace("$", "")
    abstract = " ".join(abstract.split())
    terms = [term.lower() for term in re.findall(r"[a-zA-Z0-9]+", query) if len(term) > 2]
    searchable = f"{title} {abstract}".lower()
    if terms and not any(term in searchable for term in terms):
        return []
    return [
        Paper(
            source="local",
            title=title,
            authors=[author_match.group(1)] if author_match else [],
            published=date_match.group(1) if date_match else "",
            abstract=abstract,
            url="paperX_submission/manuscript.tex",
            pdf_url="paperX_submission/manuscript.pdf",
            category="Abelian-Higgs vortices; numerical verification",
        )
    ]


def markdown_report(query: str, papers: list[Paper]) -> str:
    lines = [
        f"# Research scan: {query}",
        "",
        f"Generated {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}",
        f"\nFound {len(papers)} papers.",
    ]
    if papers and all(paper.source == "local" for paper in papers):
        lines.extend(["", "> Offline result from the repository's local manuscript archive."])
    for number, paper in enumerate(papers, 1):
        lines.extend(
            [
                "",
                f"## {number}. {paper.title}",
                "",
                f"- **Source:** {paper.source}",
                f"- **Published:** {paper.published or 'Unknown'}",
                f"- **Category / journal:** {paper.category or 'Unknown'}",
                f"- **Authors:** {', '.join(paper.authors) or 'Unknown'}",
                f"- **Paper:** {paper.url}",
                f"- **PDF:** {paper.pdf_url or 'Not available'}",
                f"- **arXiv ID:** {paper.arxiv_id or 'N/A'}",
                f"- **PubMed ID:** {paper.pubmed_id or 'N/A'}",
                f"- **DOI:** {paper.doi or 'N/A'}",
                "",
                paper.abstract,
            ]
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Search arXiv and PubMed, index results, and retrieve related evidence."
    )
    parser.add_argument("query", nargs="?", help="research topic or arXiv query syntax")
    parser.add_argument(
        "-n", "--count", type=int, default=5, help="results per source (1-100, default: 5)"
    )
    parser.add_argument(
        "--source",
        action="append",
        choices=["arxiv", "pubmed"],
        help="source to search; repeatable",
    )
    parser.add_argument(
        "--sort-by",
        choices=["relevance", "submitted_date", "last_updated_date"],
        default="relevance",
    )
    parser.add_argument(
        "--category", action="append", default=[], help="arXiv category such as cs.LG; repeatable"
    )
    parser.add_argument("--date-from", help="inclusive arXiv submission date, YYYY-MM-DD")
    parser.add_argument("--date-to", help="inclusive arXiv submission date, YYYY-MM-DD")
    parser.add_argument("-o", "--output", type=Path, help="save the evidence report as Markdown")
    args = parser.parse_args()
    query = (args.query or input("Research topic to search: ")).strip()
    if not 1 <= args.count <= 100:
        parser.error("--count must be between 1 and 100")

    try:
        state = run_research(
            query=query,
            limit=args.count,
            sources=args.source or ["arxiv", "pubmed"],
            sort_by=args.sort_by,
            categories=args.category,
            date_from=args.date_from,
            date_to=args.date_to,
        )
    except ValueError as exc:
        print(f"Search failed: {exc}")
        return 2
    papers = state.get("papers", [])
    warnings = [
        state[key]
        for key in ("arxiv_warning", "pubmed_warning", "storage_warning", "retrieval_warning")
        if state.get(key)
    ]
    if not papers:
        papers = search_local_archive(query)
        if papers:
            print("No live results; showing the matching manuscript bundled in this repository.\n")
    for warning in warnings:
        print(f"Warning: {warning}")
    if not papers:
        print(f"No papers found for {query!r}.")
        return 0

    print(f"\nTop {len(papers)} research results for: {query}\n")
    for index, paper in enumerate(papers, 1):
        date_label = f" ({paper.published})" if paper.published else ""
        print(f"{index}. {paper.title}{date_label}")
        print(f"   {paper.source} | {', '.join(paper.authors[:4])}")
        abstract_preview = paper.abstract[:600]
        if len(paper.abstract) > 600:
            abstract_preview += "..."
        print(f"   {paper.url}\n   {abstract_preview}\n")
    print(f"Stored {state.get('indexed_count', 0)} papers in ChromaDB.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown_report(query, papers), encoding="utf-8")
        print(f"Saved report to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
