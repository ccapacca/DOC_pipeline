"""Capa RAG: indexa el corpus de documentos extraídos y permite búsqueda semántica.

Patrón de producción de dos etapas: recuperar (bi-encoder) y luego reordenar
(cross-encoder / reranker).

  * Offline: retriever TF-IDF (scikit-learn) -> corre sin descargar modelos.
  * Producción: sentence-transformers (ej. gte-multilingual-base) + reranker,
    índice en pgvector/OpenSearch. Ver training/embeddings/train.py para afinar.
"""
from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field

from src.config import SETTINGS, Settings


@dataclass
class Chunk:
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


def chunk_document(doc_id: str, text: str, metadata: dict, max_chars: int = 800) -> list[Chunk]:
    """Trocea un documento en chunks por párrafos, con tope de caracteres."""
    chunks: list[Chunk] = []
    buf = ""
    for para in text.split("\n"):
        if len(buf) + len(para) + 1 > max_chars and buf:
            chunks.append(Chunk(doc_id=doc_id, text=buf.strip(), metadata=metadata))
            buf = ""
        buf += para + "\n"
    if buf.strip():
        chunks.append(Chunk(doc_id=doc_id, text=buf.strip(), metadata=metadata))
    return chunks


class BaseRetriever(abc.ABC):
    name = "base"

    @abc.abstractmethod
    def index(self, chunks: list[Chunk]) -> None: ...
    @abc.abstractmethod
    def search(self, query: str, k: int = 5) -> list[SearchHit]: ...


class TfidfRetriever(BaseRetriever):
    """Recuperación offline con TF-IDF + similitud coseno. Sin modelos externos."""

    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.matrix = None
        self.chunks: list[Chunk] = []

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        corpus = [c.text for c in chunks]
        self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if self.matrix is None or not self.chunks:
            return []
        from sklearn.metrics.pairwise import cosine_similarity

        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix)[0]
        ranked = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:k]
        return [SearchHit(chunk=self.chunks[i], score=float(sims[i])) for i in ranked if sims[i] > 0]


class SentenceTransformerRetriever(BaseRetriever):
    """Recuperación densa con sentence-transformers + reranking opcional.

    Requiere pesos descargables (Hugging Face); corre en tu entorno.
    """

    name = "sentence-transformers"

    def __init__(self, settings: Settings = SETTINGS):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(settings.embedding_model_name)
        self.reranker = None
        if settings.reranker_model_name:
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(settings.reranker_model_name)
        self.embeddings = None
        self.chunks: list[Chunk] = []

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        if chunks:
            self.embeddings = self.model.encode(
                [c.text for c in chunks], convert_to_numpy=True, normalize_embeddings=True
            )

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        if self.embeddings is None or not self.chunks:
            return []
        import numpy as np

        qv = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        sims = self.embeddings @ qv  # coseno (vectores normalizados)
        top = np.argsort(-sims)[: max(k * 4, k)]  # sobre-recupera para reordenar
        hits = [SearchHit(chunk=self.chunks[i], score=float(sims[i])) for i in top]

        if self.reranker is not None:
            pairs = [(query, h.chunk.text) for h in hits]
            scores = self.reranker.predict(pairs)
            for h, s in zip(hits, scores):
                h.score = float(s)
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]


class PgVectorRetriever(BaseRetriever):
    """Esqueleto de índice persistente en pgvector (Postgres). Para producción.

    Combina embeddings de sentence-transformers con almacenamiento en Postgres.
    Requiere la extensión `vector` y `psycopg`. Corre en tu entorno.
    """

    name = "pgvector"

    def __init__(self, settings: Settings = SETTINGS):
        import psycopg  # noqa: F401  (validación de dependencia)
        from sentence_transformers import SentenceTransformer

        self.dsn = settings.warehouse_dsn
        self.model = SentenceTransformer(settings.embedding_model_name)
        self._ensure_table()

    def _ensure_table(self) -> None:
        import psycopg

        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                "CREATE TABLE IF NOT EXISTS doc_chunks (id BIGSERIAL PRIMARY KEY,"
                " doc_id TEXT, text TEXT, embedding vector(768))"
            )
            conn.commit()

    def index(self, chunks: list[Chunk]) -> None:
        import psycopg

        embs = self.model.encode([c.text for c in chunks], normalize_embeddings=True)
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            for c, e in zip(chunks, embs):
                cur.execute(
                    "INSERT INTO doc_chunks (doc_id, text, embedding) VALUES (%s,%s,%s)",
                    (c.doc_id, c.text, list(map(float, e))),
                )
            conn.commit()

    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        import psycopg

        qv = list(map(float, self.model.encode([query], normalize_embeddings=True)[0]))
        with psycopg.connect(self.dsn) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT doc_id, text, 1 - (embedding <=> %s::vector) AS score"
                " FROM doc_chunks ORDER BY embedding <=> %s::vector LIMIT %s",
                (qv, qv, k),
            )
            rows = cur.fetchall()
        return [SearchHit(chunk=Chunk(doc_id=r[0], text=r[1]), score=float(r[2])) for r in rows]


def get_retriever(settings: Settings = SETTINGS) -> BaseRetriever:
    if settings.use_st_embeddings():
        try:
            if settings.use_external_warehouse():
                return PgVectorRetriever(settings)
            return SentenceTransformerRetriever(settings)
        except Exception as exc:  # noqa: BLE001
            print(f"[rag] Embeddings densos no disponibles ({exc}); usando TF-IDF.")
    return TfidfRetriever()
