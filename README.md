# Autonomous Scientific Discovery Agent

A multi-source literature discovery starter app. It searches arXiv and PubMed, deduplicates records, stores abstracts in ChromaDB, and retrieves related papers through a LangGraph workflow. FastAPI provides the service API and Streamlit provides the browser interface.

## Components

- **arXiv:** shared, rate-limited `arxiv.Client`; configurable relevance, submission-date, or update-date sorting; category and submission-date filters.
- **PubMed:** NCBI E-utilities search and article metadata retrieval. Set `NCBI_EMAIL` in `.env` to identify the application to NCBI.
- **LangGraph:** parallel source retrieval followed by deduplication, indexing, and related-paper retrieval.
- **ChromaDB:** persistent vector collection keyed by stable arXiv IDs, PubMed IDs, or DOI/URL.
- **FastAPI:** JSON search API at `/search`, health endpoint at `/health`, and interactive API documentation at `/docs`.
- **Streamlit:** search form, evidence cards, related archived papers, and Markdown report download.
- **Docker Compose:** runs the API, UI, and ChromaDB with persistent storage and CPU/memory limits.

## Run with Docker

Install Docker Desktop, then from the repository root:

```bash
docker compose up --build
```

Open [http://localhost:8501](http://localhost:8501) for the UI or [http://localhost:8000/docs](http://localhost:8000/docs) for the API. ChromaDB remains on the internal Compose network and persists in the `chroma-data` volume.

To set the optional NCBI contact address, copy `.env.example` to `.env` and fill in `NCBI_EMAIL` before starting Compose.

## Deploy the UI on Streamlit Community Cloud

The Streamlit app runs the LangGraph workflow and ChromaDB in the same process when `API_BASE_URL` is not set, so it can run as a standalone Community Cloud app. In Streamlit Community Cloud, choose this repository, the `main` branch, and `ui/app.py` as the app file. The local ChromaDB data is ephemeral on Community Cloud and may be cleared when the app restarts. For durable storage or a separately hosted API, deploy the API and ChromaDB elsewhere and set `API_BASE_URL` in the app's Streamlit secrets to the API's public base URL.

## Run locally

Requires Python 3.11 or newer. Using the Python launcher on Windows:

```powershell
py -3.12 -m pip install -r requirements.txt
Copy-Item .env.example .env
py -3.12 -m uvicorn api.main:app --reload
```

In a second terminal, start Streamlit:

```powershell
$env:API_BASE_URL = "http://localhost:8000"
py -3.12 -m streamlit run ui/app.py
```

For a terminal-only scan:

```powershell
py -3.12 main.py "graph neural networks" --source arxiv --source pubmed --sort-by submitted_date --category cs.LG --date-from 2024-01-01 --date-to 2026-12-31 --output outputs/graph-neural-networks.md
```

Options include `--count` (1-100), repeatable `--source`, `--sort-by` (`relevance`, `submitted_date`, `last_updated_date`), repeatable `--category`, `--date-from`, `--date-to`, and `--output`.

## Quality checks

Install development tools with `py -3.12 -m pip install -e ".[dev]"`, then run:

```powershell
ruff check main.py api ingestion research_agent ui tests
ruff format main.py api ingestion research_agent ui tests
pytest
```

GitHub Actions runs Ruff and the mocked arXiv loader test. The test does not call arXiv.

The repository's `paperX_submission/` directory is a separate reproducible numerical study with its own instructions. This app does not execute generated Python; running future experiment code will require a separately isolated sandbox.
