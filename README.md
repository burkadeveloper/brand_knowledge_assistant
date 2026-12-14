# brand_knowledge_assistant
# Full Brand Knowledge Assistant

A brand knowledge assistant that ingests website pages and blog posts, deduplicates unchanged or mirrored content, retrieves relevant passages via hybrid search (BM25 + dense vector similarity with Reciprocal Rank Fusion), cites its sources inline, and honestly abstains (`"I don't know..."`) when the answer is not in the knowledge base.

## Features

- **Automated Ingestion & Daily Sync (`sync_daily_updates`)**: Pulls website HTML pages (`requests` + `BeautifulSoup`) and RSS/Atom blog feeds (`feedparser`) on a daily schedule.
- **URL & Content Deduplication (`KnowledgeStore`)**: Normalizes canonical URLs and computes SHA-256 content hashes in SQLite (`knowledge_state.db`) so identical or unchanged pages and cross-posted URLs are skipped rather than re-indexed.
- **Hybrid Search (`HybridRetriever`)**: Combines lexical **BM25** (`rank-bm25`) and L2-normalized **dense vector cosine similarity** using **Reciprocal Rank Fusion (RRF)**, with optional filtering by `source_type` (`web_page` or `blog_post`).
- **Cited Answers & Abstention Guardrail (`BrandKnowledgeAssistant`)**: Attaches `[Source N]` citations to every claim and enforces relevance/keyword-overlap thresholds so out-of-scope questions return `"I don't know based on the available brand pages and blog posts."`

## Repository Structure

- `brand_knowledge_assistant.py` — End-to-end ingestion, SQLite deduplication store, chunker, hybrid retriever, citation-verified answerer, and runnable demo.
- `requirements.txt` — Python dependencies.
- `README.md` — Architecture overview and setup guide.

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
