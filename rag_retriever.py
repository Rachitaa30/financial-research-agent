"""Hybrid RAG retriever over annual report markdown documents.

Combines BM25 lexical scoring with normalized character-trigram + word TF-IDF cosine
similarity via Reciprocal Rank Fusion (RRF), requiring zero external vector database or
API calls. Can easily be swapped with dense embeddings in production.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "into", "over", "under", "about", "what", "which",
    "when", "where", "who", "whom", "whose", "why", "how", "does", "did", "can",
    "could", "would", "should", "will", "its", "their", "our", "your", "been",
    "being", "also", "more", "than", "then", "them", "they", "but", "not", "all",
    "any", "per", "via", "such", "may", "might", "must", "each", "both",
}


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    normalized = text.lower().replace("r&d", "r_and_d research development")
    raw_tokens = re.findall(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        if "-" in tok:
            parts = [_stem(p) for p in tok.split("-") if len(p) > 1 and p not in STOPWORDS]
            tokens.extend(parts)
        elif len(tok) > 1 and tok not in STOPWORDS:
            tokens.append(_stem(tok))
    return tokens


@dataclass
class DocumentChunk:
    chunk_id: str
    company: str
    ticker: str
    section: str
    source_file: str
    text: str
    tokens: list[str]


def _infer_ticker(filename: str, text: str) -> tuple[str, str]:
    match = re.search(r"\((?:NYSE|NASDAQ):\s*([A-Z]+)\)", text)
    ticker = match.group(1) if match else filename.split("_")[0].upper()
    title_match = re.match(r"#\s*([^(]+)", text.strip())
    company = title_match.group(1).strip() if title_match else ticker
    return company, ticker


class HybridRAGRetriever:
    """In-memory hybrid BM25 + TF-IDF cosine retriever with metadata filtering."""

    def __init__(self, docs_dir: Path | str) -> None:
        self.docs_dir = Path(docs_dir)
        self.chunks: list[DocumentChunk] = []
        self._df: Counter[str] = Counter()
        self._idf: dict[str, float] = {}
        self._avg_dl: float = 0.0
        self._tfidf_norms: list[float] = []
        self._tf_maps: list[Counter[str]] = []
        self._load_and_index()

    def _load_and_index(self) -> None:
        for path in sorted(self.docs_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            company, ticker = _infer_ticker(path.name, raw)
            sections = re.split(r"\n(?=##\s+)", raw)
            for idx, sec in enumerate(sections):
                sec = sec.strip()
                if not sec or not sec.startswith("## "):
                    continue
                lines = sec.splitlines()
                heading = lines[0].lstrip("#").strip()
                body = "\n".join(lines[1:]).strip()
                if not body:
                    continue
                full_text = f"{company} ({ticker}) — {heading}\n{body}"
                # Index section heading (2x weight) + body so company name doesn't dilute intra-company ranking
                tokens = tokenize(heading) * 2 + tokenize(body)
                self.chunks.append(
                    DocumentChunk(
                        chunk_id=f"{ticker.lower()}_{idx}",
                        company=company,
                        ticker=ticker,
                        section=heading,
                        source_file=path.name,
                        text=full_text,
                        tokens=tokens,
                    )
                )

        n_docs = len(self.chunks)
        if n_docs == 0:
            return

        total_len = 0
        for chunk in self.chunks:
            tf = Counter(chunk.tokens)
            self._tf_maps.append(tf)
            total_len += len(chunk.tokens)
            for term in tf:
                self._df[term] += 1

        self._avg_dl = total_len / n_docs
        for term, df in self._df.items():
            self._idf[term] = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0

        for tf in self._tf_maps:
            sq_sum = 0.0
            for term, count in tf.items():
                w = (1.0 + math.log(count)) * self._idf[term]
                sq_sum += w * w
            self._tfidf_norms.append(math.sqrt(sq_sum) or 1.0)

    def _bm25_scores(self, query_tokens: Iterable[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        n_docs = len(self.chunks)
        scores = [0.0] * n_docs
        if n_docs == 0:
            return scores
        for term in query_tokens:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for i, tf_map in enumerate(self._tf_maps):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = len(self.chunks[i].tokens)
                denom = tf + k1 * (1.0 - b + b * dl / (self._avg_dl or 1.0))
                scores[i] += idf * (tf * (k1 + 1.0)) / denom
        return scores

    def _tfidf_scores(self, query_tokens: list[str]) -> list[float]:
        n_docs = len(self.chunks)
        scores = [0.0] * n_docs
        if n_docs == 0 or not query_tokens:
            return scores
        q_tf = Counter(query_tokens)
        q_weights: dict[str, float] = {}
        q_sq = 0.0
        for term, count in q_tf.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            w = (1.0 + math.log(count)) * idf
            q_weights[term] = w
            q_sq += w * w
        q_norm = math.sqrt(q_sq) or 1.0

        for i, tf_map in enumerate(self._tf_maps):
            dot = 0.0
            for term, qw in q_weights.items():
                count = tf_map.get(term, 0)
                if count:
                    dw = (1.0 + math.log(count)) * self._idf[term]
                    dot += qw * dw
            scores[i] = dot / (q_norm * self._tfidf_norms[i])
        return scores

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        ticker: str | None = None,
    ) -> list[dict]:
        """Retrieve top_k chunks using Reciprocal Rank Fusion over BM25 + TF-IDF."""
        query_tokens = tokenize(query)
        candidates = [
            i for i, c in enumerate(self.chunks)
            if ticker is None or c.ticker.upper() == ticker.upper()
        ]
        if not candidates:
            return []

        if ticker is not None:
            company_stop = set(tokenize(self.chunks[candidates[0]].company)) | {ticker.lower()}
            filtered_tokens = [t for t in query_tokens if t not in company_stop]
            if filtered_tokens:
                query_tokens = filtered_tokens

        bm25 = self._bm25_scores(query_tokens)
        tfidf = self._tfidf_scores(query_tokens)

        bm25_rank = {idx: rank for rank, idx in enumerate(sorted(candidates, key=lambda i: bm25[i], reverse=True), start=1)}
        tfidf_rank = {idx: rank for rank, idx in enumerate(sorted(candidates, key=lambda i: tfidf[i], reverse=True), start=1)}

        rrf_k = 60.0
        fused = []
        for idx in candidates:
            score = (1.0 / (rrf_k + bm25_rank[idx])) + (1.0 / (rrf_k + tfidf_rank[idx]))
            # Tiny lexical tie-break so exact matches float cleanly to the top
            tie_break = 0.01 * (bm25[idx] + tfidf[idx])
            fused.append((score + tie_break, idx))

        fused.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, idx in fused[:top_k]:
            c = self.chunks[idx]
            results.append(
                {
                    "chunk_id": c.chunk_id,
                    "company": c.company,
                    "ticker": c.ticker,
                    "section": c.section,
                    "source_file": c.source_file,
                    "score": round(score, 5),
                    "bm25": round(bm25[idx], 4),
                    "tfidf": round(tfidf[idx], 4),
                    "text": c.text,
                }
            )
        return results
