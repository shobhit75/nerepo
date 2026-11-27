from datetime import datetime, timezone
from types import SimpleNamespace

import arxiv
from ingestion import arxiv_loader


def test_search_papers_normalizes_metadata_and_builds_filtered_search(monkeypatch):
    result = SimpleNamespace(
        entry_id="https://arxiv.org/abs/2501.12345v2",
        title="A   useful\n research result",
        authors=[SimpleNamespace(name="Ada Author")],
        published=datetime(2025, 1, 2, tzinfo=timezone.utc),
        summary="First abstract line.\n\nSecond abstract line.",
        pdf_url="https://arxiv.org/pdf/2501.12345",
        primary_category="cs.LG",
        doi="10.1234/example",
    )

    class FakeClient:
        def results(self, search):
            self.search = search
            return iter([result])

    client = FakeClient()
    monkeypatch.setattr(arxiv_loader, "_ARXIV_CLIENT", client)

    papers = arxiv_loader.search_papers(
        "graph learning",
        max_results=7,
        sort_by="submitted_date",
        categories=["cs.LG", "stat.ML"],
        date_from="2025-01-01",
        date_to="2025-12-31",
    )

    assert len(papers) == 1
    paper = papers[0]
    assert paper.arxiv_id == "2501.12345"
    assert paper.stable_id == "arxiv:2501.12345"
    assert paper.abstract == "First abstract line. Second abstract line."
    assert paper.authors == ["Ada Author"]
    assert client.search.max_results == 7
    assert client.search.sort_by == arxiv.SortCriterion.SubmittedDate
    assert "cat:cs.LG" in client.search.query
    assert "cat:stat.ML" in client.search.query
    assert "submittedDate:[202501010000 TO 202512312359]" in client.search.query
