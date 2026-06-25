"""Tests del módulo RAG (TfidfRetriever + chunk_document).

Corre en modo offline: sin modelos externos, sin red.
"""
from __future__ import annotations

import os

import pytest

os.environ["FORCE_OFFLINE"] = "1"

from src.rag import Chunk, TfidfRetriever, chunk_document


# ── chunk_document ────────────────────────────────────────────────────────────

def test_chunk_document_produce_chunks():
    texto = "Párrafo uno.\n\nPárrafo dos.\n\nPárrafo tres."
    chunks = chunk_document("doc-1", texto, {})
    assert len(chunks) >= 1
    assert all(isinstance(c, Chunk) for c in chunks)
    assert all(c.doc_id == "doc-1" for c in chunks)


def test_chunk_document_texto_corto_da_un_chunk():
    texto = "Solo una línea."
    chunks = chunk_document("doc-x", texto, {"tipo": "factura"})
    assert len(chunks) == 1
    assert chunks[0].text == "Solo una línea."
    assert chunks[0].metadata == {"tipo": "factura"}


def test_chunk_document_respeta_max_chars():
    # Un párrafo largo; con max_chars=50 debe producir varios chunks
    lineas = [f"Palabra{i}" * 8 for i in range(10)]
    texto = "\n".join(lineas)
    chunks = chunk_document("doc-2", texto, {}, max_chars=50)
    assert len(chunks) > 1


def test_chunk_document_texto_vacio_no_crash():
    chunks = chunk_document("doc-v", "", {})
    assert chunks == []


# ── TfidfRetriever ────────────────────────────────────────────────────────────

def _retriever_con_corpus() -> TfidfRetriever:
    r = TfidfRetriever()
    r.index([
        Chunk(doc_id="inv-001", text="Factura ACME por servicios de consultoría 1000 PEN"),
        Chunk(doc_id="ctr-001", text="Contrato de arrendamiento entre Empresa A y Empresa B"),
        Chunk(doc_id="inv-002", text="Factura Proveedor XYZ por materiales de construcción"),
    ])
    return r


def test_search_retorna_hits_ordenados_por_score():
    r = _retriever_con_corpus()
    hits = r.search("factura ACME consultoría", k=3)
    assert len(hits) >= 1
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_hit_relevante_aparece_primero():
    r = _retriever_con_corpus()
    hits = r.search("arrendamiento contrato", k=3)
    assert hits[0].chunk.doc_id == "ctr-001"


def test_search_retorna_como_maximo_k_hits():
    r = _retriever_con_corpus()
    hits = r.search("factura", k=2)
    assert len(hits) <= 2


def test_search_indice_vacio_retorna_lista_vacia():
    r = TfidfRetriever()
    assert r.search("cualquier cosa") == []


def test_search_query_sin_match_retorna_lista_vacia():
    r = _retriever_con_corpus()
    # término que definitivamente no aparece en el corpus
    hits = r.search("xyzzy frobozz quux")
    assert hits == []


def test_index_reemplaza_corpus_anterior():
    r = TfidfRetriever()
    r.index([Chunk(doc_id="a", text="texto original")])
    r.index([Chunk(doc_id="b", text="texto nuevo completamente diferente")])
    hits = r.search("nuevo", k=5)
    assert all(h.chunk.doc_id == "b" for h in hits)
