import hashlib
import json
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import feedparser
import numpy as np
import requests
from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi


# ==============================================================================
# 1. Data Models
# ==============================================================================
@dataclass
class Document:
    doc_id: str
    url: str
    title: str
    source_type: str  # "web_page" | "blog_post"
    content: str
    published_at: str
    content_hash: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    url: str
    title: str
    source_type: str
    published_at: str
    text: str
    chunk_index: int


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    bm25_rank: Optional[int] = None
    vec_rank: Optional[int] = None


# ==============================================================================
# 2. Ingestion, Normalization & Deduplication Store (SQLite)
# ==============================================================================
class KnowledgeStore:
    def __init__(self, db_path: str = "knowledge_state.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self._init_db()

    def _init_db(self):
        cur = self.conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                url TEXT UNIQUE,
                title TEXT,
                source_type TEXT,
                content TEXT,
                published_at TEXT,
                content_hash TEXT,
                updated_at TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT,
                url TEXT,
                title TEXT,
                source_type TEXT,
                published_at TEXT,
                text TEXT,
                chunk_index INTEGER,
                embedding TEXT,
                FOREIGN KEY (doc_id) REFERENCES documents (doc_id)
            )
        """)
        self.conn.commit()

    @staticmethod
    def compute_hash(text: str) -> str:
        normalized = re.sub(r"\s+", " ", text.strip().lower())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def canonical_url(url: str) -> str:
        parsed = urlparse(url.strip())
        clean_path = parsed.path.rstrip("/") or "/"
        return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{clean_path}"

    def get_doc_by_url(self, url: str) -> Optional[Tuple]:
        cur = self.conn.cursor()
        cur.execute("SELECT doc_id, content_hash FROM documents WHERE url = ?", (url,))
        return cur.fetchone()

    def has_identical_hash(self, content_hash: str) -> bool:
        cur = self.conn.cursor()
        cur.execute("SELECT 1 FROM documents WHERE content_hash = ? LIMIT 1", (content_hash,))
        return cur.fetchone() is not None

    def upsert_document(self, doc: Document, chunks_with_vecs: List[Tuple[Chunk, np.ndarray]]):
        cur = self.conn.cursor()
        now = datetime.now(timezone.utc).isoformat()
        cur.execute("""
            INSERT INTO documents (doc_id, url, title, source_type, content, published_at, content_hash, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                title = excluded.title,
                source_type = excluded.source_type,
                content = excluded.content,
                published_at = excluded.published_at,
                content_hash = excluded.content_hash,
                updated_at = excluded.updated_at
        """, (
            doc.doc_id,
            doc.url,
            doc.title,
            doc.source_type,
            doc.content,
            doc.published_at,
            doc.content_hash,
            now,
        ))

        cur.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
        for chunk, vec in chunks_with_vecs:
            cur.execute("""
                INSERT INTO chunks (chunk_id, doc_id, url, title, source_type, published_at, text, chunk_index, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id,
                chunk.doc_id,
                chunk.url,
                chunk.title,
                chunk.source_type,
                chunk.published_at,
                chunk.text,
                chunk.chunk_index,
                json.dumps(vec.tolist()),
            ))
        self.conn.commit()

    def load_all_chunks(self) -> List[Tuple[Chunk, np.ndarray]]:
        cur = self.conn.cursor()
        cur.execute("""
            SELECT chunk_id, doc_id, url, title, source_type, published_at, text, chunk_index, embedding
            FROM chunks
            ORDER BY doc_id, chunk_index
        """)
        results = []
        for row in cur.fetchall():
            chunk = Chunk(
                chunk_id=row[0],
                doc_id=row[1],
                url=row[2],
                title=row[3],
                source_type=row[4],
                published_at=row[5],
                text=row[6],
                chunk_index=row[7],
            )
            vec = np.array(json.loads(row[8]), dtype=np.float32)
            results.append((chunk, vec))
        return results

    def close(self):
        self.conn.close()


# ==============================================================================
# 3. Crawlers, Chunking & Embeddings
# ==============================================================================
class BrandFetcher:
    def __init__(self, timeout: int = 12, user_agent: str = "BrandKnowledgeBot/1.0"):
        self.timeout = timeout
        self.headers = {"User-Agent": user_agent}

    def fetch_web_page(self, url: str) -> Optional[Document]:
        try:
            resp = requests.get(url, headers=self.headers, timeout=self.timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "noscript", "header"]):
                tag.decompose()
            title = (soup.title.string.strip() if soup.title and soup.title.string else url)
            lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
            content = "\n".join(lines)
            if len(content) < 30:
                return None
            canon = KnowledgeStore.canonical_url(url)
            content_hash = KnowledgeStore.compute_hash(content)
            doc_id = hashlib.md5(canon.encode("utf-8")).hexdigest()[:12]
            return Document(
                doc_id=doc_id,
                url=canon,
                title=title,
                source_type="web_page",
                content=content,
                published_at=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                content_hash=content_hash,
            )
        except Exception as exc:
            print(f"[WARN] Failed fetching web page {url}: {exc}")
            return None

    def fetch_blog_feed(self, feed_url: str, max_items: int = 25) -> List[Document]:
        docs: List[Document] = []
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries[:max_items]:
                link = entry.get("link") or feed_url
                canon = KnowledgeStore.canonical_url(link)
                title = entry.get("title", "Untitled Post").strip()
                raw_html = ""
                if entry.get("content") and len(entry.content) > 0:
                    raw_html = entry.content[0].get("value", "")
                elif entry.get("summary"):
                    raw_html = entry.get("summary", "")
                text = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
                if not text:
                    # Fallback to fetching article page if feed only gives summary/link
                    fetched = self.fetch_web_page(canon)
                    if fetched:
                        fetched.source_type = "blog_post"
                        docs.append(fetched)
                    continue
                full_text = f"{title}\n{text}"
                content_hash = KnowledgeStore.compute_hash(full_text)
                doc_id = hashlib.md5(canon.encode("utf-8")).hexdigest()[:12]
                pub = entry.get("published", "")[:10] or datetime.now(timezone.utc).strftime("%Y-%m-%d")
                docs.append(
                    Document(
                        doc_id=doc_id,
                        url=canon,
                        title=title,
                        source_type="blog_post",
                        content=full_text,
                        published_at=pub,
                        content_hash=content_hash,
                    )
                )
        except Exception as exc:
            print(f"[WARN] Failed fetching blog feed {feed_url}: {exc}")
        return docs


def chunk_document(doc: Document, chunk_size: int = 500, overlap: int = 80) -> List[Chunk]:
    words = doc.content.split()
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    chunks: List[Chunk] = []
    idx = 0
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_size])
        if not piece.strip():
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}_c{idx}",
                doc_id=doc.doc_id,
                url=doc.url,
                title=doc.title,
                source_type=doc.source_type,
                published_at=doc.published_at,
                text=piece,
                chunk_index=idx,
            )
        )
        idx += 1
        if start + chunk_size >= len(words):
            break
    return chunks


class HashingEmbedder:
    """
    Deterministic, zero-dependency dense-style feature embedder using hashed
    word + character n-grams with L2 normalization. Replace `embed()` with
    SentenceTransformers or an API embedding client in production.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9_]+", text.lower())

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = self._tokenize(text)
        if not tokens:
            return vec

        for tok in tokens:
            h1 = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % self.dim
            h2 = int(hashlib.sha1(tok.encode("utf-8")).hexdigest(), 16) % self.dim
            vec[h1] += 1.0
            vec[h2] += 0.5

        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]}_{tokens[i+1]}"
            hb = int(hashlib.md5(bigram.encode("utf-8")).hexdigest(), 16) % self.dim
            vec[hb] += 0.75

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


# ==============================================================================
# 4. Hybrid Search Engine (BM25 + Vector Cosine + Reciprocal Rank Fusion)
# ==============================================================================
class HybridRetriever:
    def __init__(self, chunks_and_vecs: List[Tuple[Chunk, np.ndarray]], embedder: HashingEmbedder):
        self.embedder = embedder
        self.chunks: List[Chunk] = [c for c, _ in chunks_and_vecs]
        self.matrix: np.ndarray = (
            np.vstack([v for _, v in chunks_and_vecs]) if chunks_and_vecs else np.zeros((0, embedder.dim))
        )
        tokenized_corpus = [self._tokenize(f"{c.title} {c.text}") for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9_]+", text.lower())

    def search(
        self,
        query: str,
        top_k: int = 5,
        rrf_k: int = 60,
        source_type: Optional[str] = None,
    ) -> List[SearchHit]:
        if not self.chunks:
            return []

        eligible_indices = [
            i for i, c in enumerate(self.chunks) if source_type is None or c.source_type == source_type
        ]
        if not eligible_indices:
            return []

        q_tokens = self._tokenize(query)
        q_vec = self.embedder.embed(query)

        # BM25 scores across corpus
        bm25_scores = self.bm25.get_scores(q_tokens) if self.bm25 else np.zeros(len(self.chunks))
        bm25_ranked = sorted(eligible_indices, key=lambda idx: bm25_scores[idx], reverse=True)
        bm25_rank_map = {idx: rank + 1 for rank, idx in enumerate(bm25_ranked)}

        # Dense cosine similarity scores (vectors are L2-normalized)
        vec_scores = self.matrix @ q_vec if len(self.matrix) > 0 else np.zeros(len(self.chunks))
        vec_ranked = sorted(eligible_indices, key=lambda idx: vec_scores[idx], reverse=True)
        vec_rank_map = {idx: rank + 1 for rank, idx in enumerate(vec_ranked)}

        # Reciprocal Rank Fusion (RRF)
        fused: List[SearchHit] = []
        for idx in eligible_indices:
            b_rank = bm25_rank_map[idx]
            v_rank = vec_rank_map[idx]
            # Slight lexical/semantic tie-breaker so zero-overlap queries stay grounded
            rrf_score = (1.0 / (rrf_k + b_rank)) + (1.0 / (rrf_k + v_rank))
            if bm25_scores[idx] <= 0 and vec_scores[idx] <= 0.05:
                rrf_score *= 0.1
            fused.append(
                SearchHit(
                    chunk=self.chunks[idx],
                    score=float(rrf_score),
                    bm25_rank=b_rank,
                    vec_rank=v_rank,
                )
            )

        fused.sort(key=lambda h: h.score, reverse=True)
        return fused[:top_k]


# ==============================================================================
# 5. Grounded Answerer with Citations & Honest "I don't know"
# ==============================================================================
class BrandKnowledgeAssistant:
    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "what", "when", "where",
        "who", "why", "how", "do", "does", "did", "can", "could", "should",
        "would", "for", "to", "of", "in", "on", "at", "by", "with", "from",
        "about", "it", "this", "that", "your", "our", "their", "my", "me",
    }

    def __init__(
        self,
        store: KnowledgeStore,
        fetcher: BrandFetcher,
        embedder: Optional[HashingEmbedder] = None,
        min_relevance_score: float = 0.022,
    ):
        self.store = store
        self.fetcher = fetcher
        self.embedder = embedder or HashingEmbedder()
        self.min_relevance_score = min_relevance_score
        self.retriever = HybridRetriever(self.store.load_all_chunks(), self.embedder)

    def sync_daily_updates(
        self,
        page_urls: List[str],
        blog_feeds: List[str],
        seed_documents: Optional[List[Document]] = None,
    ) -> Dict[str, int]:
        stats = {"fetched": 0, "indexed_new_or_updated": 0, "skipped_duplicates": 0}
        candidates: List[Document] = []

        if seed_documents:
            candidates.extend(seed_documents)

        for url in page_urls:
            doc = self.fetcher.fetch_web_page(url)
            if doc:
                candidates.append(doc)

        for feed in blog_feeds:
            candidates.extend(self.fetcher.fetch_blog_feed(feed))

        stats["fetched"] = len(candidates)

        for doc in candidates:
            existing = self.store.get_doc_by_url(doc.url)
            if existing and existing[1] == doc.content_hash:
                stats["skipped_duplicates"] += 1
                continue

            # Exact duplicate content under a different URL
            if not existing and self.store.has_identical_hash(doc.content_hash):
                stats["skipped_duplicates"] += 1
                continue

            chunks = chunk_document(doc)
            chunks_with_vecs = [(ch, self.embedder.embed(f"{ch.title} {ch.text}")) for ch in chunks]
            self.store.upsert_document(doc, chunks_with_vecs)
            stats["indexed_new_or_updated"] += 1

        # Refresh retriever index in memory
        self.retriever = HybridRetriever(self.store.load_all_chunks(), self.embedder)
        return stats

    @classmethod
    def _content_keywords(cls, text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9_]{3,}", text.lower())
        return [t for t in tokens if t not in cls.STOPWORDS]

    def answer(self, question: str, top_k: int = 4, source_type: Optional[str] = None) -> Dict[str, Any]:
        hits = self.retriever.search(question, top_k=top_k, source_type=source_type)

        if not hits or hits[0].score < self.min_relevance_score:
            return {
                "answer": "I don't know based on the available brand pages and blog posts.",
                "citations": [],
                "grounded": False,
            }

        q_keywords = set(self._content_keywords(question))
        top_text = " ".join(h.chunk.text.lower() for h in hits[:2])
        overlap_count = sum(1 for kw in q_keywords if kw in top_text)

        # If the user asks about specific terms not present in top retrieved chunks, abstain
        if q_keywords and overlap_count == 0:
            return {
                "answer": "I don't know based on the available brand pages and blog posts.",
                "citations": [],
                "grounded": False,
            }

        # Select supporting sentences that share keywords with the question
        citations: List[Dict[str, str]] = []
        seen_urls = set()
        selected_lines: List[str] = []

        for idx, hit in enumerate(hits, start=1):
            c = hit.chunk
            if c.url not in seen_urls:
                seen_urls.add(c.url)
                citations.append({
                    "source_number": str(len(citations) + 1),
                    "title": c.title,
                    "url": c.url,
                    "source_type": c.source_type,
                    "published_at": c.published_at,
                })
            src_num = next(
                item["source_number"] for item in citations if item["url"] == c.url
            )

            sentences = re.split(r"(?<=[.!?])\s+", c.text)
            for sent in sentences:
                s_lower = sent.lower()
                if any(kw in s_lower for kw in q_keywords):
                    clean_sent = sent.strip()
                    if clean_sent and f"[Source {src_num}]" not in clean_sent:
                        selected_lines.append(f"- {clean_sent} [Source {src_num}]")
                        break

        if not selected_lines:
            first = hits[0].chunk
            selected_lines.append(f"- {first.text[:260].strip()} [Source 1]")

        answer_text = "Here is what I found from the brand's knowledge base:\n" + "\n".join(selected_lines[:3])

        # Guardrail: verify every claim line contains a valid [Source N] citation
        valid_tags = {f"[Source {item['source_number']}]" for item in citations}
        for line in selected_lines[:3]:
            if not any(tag in line for tag in valid_tags):
                return {
                    "answer": "I don't know based on the available brand pages and blog posts.",
                    "citations": [],
                    "grounded": False,
                }

        return {
            "answer": answer_text,
            "citations": citations,
            "grounded": True,
        }


# ==============================================================================
# 6. Demo & Daily Loop Runner
# ==============================================================================
def build_sample_brand_docs() -> List[Document]:
    samples = [
        (
            "https://example-brand.com/pricing",
            "Starter & Pro Plans",
            "web_page",
            "2026-11-10",
            "The Starter plan costs $29 per month and includes up to 5 team seats and 10,000 monthly API calls. "
            "The Pro plan costs $99 per month and adds SSO, priority support, and 100,000 monthly API calls.",
        ),
        (
            "https://example-brand.com/pricing/",  # Duplicate URL variant
            "Starter & Pro Plans",
            "web_page",
            "2026-11-10",
            "The Starter plan costs $29 per month and includes up to 5 team seats and 10,000 monthly API calls. "
            "The Pro plan costs $99 per month and adds SSO, priority support, and 100,000 monthly API calls.",
        ),
        (
            "https://example-brand.com/blog/hybrid-search-release",
            "Why We Shipped Hybrid Search",
            "blog_post",
            "2026-12-01",
            "Published December 1, 2026. Our new hybrid search combines BM25 keyword matching with dense vector "
            "embeddings using Reciprocal Rank Fusion. Customers searching exact SKUs or policy codes see higher precision.",
        ),
        (
            "https://example-brand.com/security",
            "Data Security & Retention",
            "web_page",
            "2026-10-15",
            "All customer data is encrypted in transit using TLS 1.3 and at rest using AES-256. "
            "Audit logs are retained for 90 days on Starter and 365 days on Pro.",
        ),
    ]
    docs = []
    for url, title, stype, pub, body in samples:
        canon = KnowledgeStore.canonical_url(url)
        docs.append(
            Document(
                doc_id=hashlib.md5(canon.encode("utf-8")).hexdigest()[:12],
                url=canon,
                title=title,
                source_type=stype,
                content=body,
                published_at=pub,
                content_hash=KnowledgeStore.compute_hash(body),
            )
        )
    return docs


def run_demo():
    db_file = "brand_knowledge_demo.db"
    if os.path.exists(db_file):
        os.remove(db_file)

    store = KnowledgeStore(db_file)
    fetcher = BrandFetcher()
    assistant = BrandKnowledgeAssistant(store=store, fetcher=fetcher)

    # 1. Initial sync (with an intentional duplicate URL/content)
    seed_docs = build_sample_brand_docs()
    sync_1 = assistant.sync_daily_updates(page_urls=[], blog_feeds=[], seed_documents=seed_docs)
    print("Sync #1 (initial):", sync_1)

    # 2. Second sync with same docs -> should skip duplicates
    sync_2 = assistant.sync_daily_updates(page_urls=[], blog_feeds=[], seed_documents=seed_docs)
    print("Sync #2 (dedup check):", sync_2)

    # 3. Ask grounded questions + an unanswerable question
    questions = [
        "How much does the Pro plan cost and how many API calls does it include?",
        "How does hybrid search combine keyword and vector results?",
        "What is the brand's refund policy for annual enterprise contracts?",
    ]

    for q in questions:
        print("\n" + "=" * 60)
        print("Q:", q)
        res = assistant.answer(q)
        print(res["answer"])
        if res["citations"]:
            print("\nSources:")
            for c in res["citations"]:
                print(f"  [Source {c['source_number']}] {c['title']} ({c['source_type']}, {c['published_at']}) -> {c['url']}")

    store.close()


if __name__ == "__main__":
    # For scheduled daily runs in production, pass real URLs & RSS/Atom feed URLs:
    #
    # store = KnowledgeStore("knowledge_state.db")
    # assistant = BrandKnowledgeAssistant(store=store, fetcher=BrandFetcher())
    # assistant.sync_daily_updates(
    #     page_urls=["https://yourbrand.com", "https://yourbrand.com/pricing"],
    #     blog_feeds=["https://yourbrand.com/blog/feed.xml"],
    # )
    # while True:
    #     time.sleep(86400)
    #     assistant.sync_daily_updates(...)
    run_demo()