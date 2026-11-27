"""ChromaDB persistence and similarity search for research-paper records."""

from __future__ import annotations

import os
import time
from functools import lru_cache

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from dotenv import load_dotenv
from ingestion.arxiv_loader import Paper

COLLECTION_NAME = "research_papers"
load_dotenv()


class PaperVectorStore:
    """Store abstracts and retrieve related evidence from ChromaDB."""

    def __init__(self) -> None:
        host = os.getenv("CHROMA_HOST", "").strip()
        if host:
            port = int(os.getenv("CHROMA_PORT", "8000"))
            last_error: Exception | None = None
            for attempt in range(20):
                try:
                    self.client = chromadb.HttpClient(host=host, port=port)
                    self.client.heartbeat()
                    break
                except Exception as exc:  # Chroma raises client-specific connection errors.
                    last_error = exc
                    if attempt == 19:
                        raise RuntimeError(
                            f"Could not connect to ChromaDB at {host}:{port}: {exc}"
                        ) from exc
                    time.sleep(1)
            if last_error and not hasattr(self, "client"):
                raise RuntimeError(f"Could not connect to ChromaDB: {last_error}") from last_error
        else:
            path = os.getenv("CHROMA_PATH", "chroma_db")
            self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=DefaultEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_papers(self, papers: list[Paper]) -> int:
        if not papers:
            return 0
        self.collection.upsert(
            ids=[paper.stable_id for paper in papers],
            documents=[f"{paper.title}\n\n{paper.abstract}".strip() for paper in papers],
            metadatas=[
                {
                    key: value
                    for key, value in {
                        "source": paper.source,
                        "title": paper.title,
                        "authors": ", ".join(paper.authors),
                        "published": paper.published,
                        "url": paper.url,
                        "pdf_url": paper.pdf_url,
                        "category": paper.category,
                        "arxiv_id": paper.arxiv_id,
                        "pubmed_id": paper.pubmed_id,
                        "doi": paper.doi,
                    }.items()
                    if value
                }
                for paper in papers
            ],
        )
        return len(papers)

    def search(self, query: str, limit: int = 5) -> list[dict]:
        count = self.collection.count()
        if not count:
            return []
        result = self.collection.query(
            query_texts=[query],
            n_results=min(limit, count),
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        return [
            {
                "id": paper_id,
                "document": documents[index] if index < len(documents) else "",
                "metadata": metadatas[index] if index < len(metadatas) else {},
                "distance": distances[index] if index < len(distances) else None,
            }
            for index, paper_id in enumerate(ids)
        ]

    def health(self) -> bool:
        self.client.heartbeat()
        return True


@lru_cache(maxsize=1)
def get_vector_store() -> PaperVectorStore:
    """Share one Chroma client/collection within each application process."""
    return PaperVectorStore()
