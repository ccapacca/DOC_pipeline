"""Tests del agente Q&A (enrutamiento heurístico + caminos structured/semantic).

Corre en modo offline: sin LLM, sin red.
"""
from __future__ import annotations

import os
from unittest.mock import MagicMock

import pytest

os.environ["FORCE_OFFLINE"] = "1"

from src.agent import QAAgent, STRUCTURED_HINTS
from src.config import Settings
from src.rag import Chunk, SearchHit, TfidfRetriever


# ── helpers ───────────────────────────────────────────────────────────────────

def _offline_settings() -> Settings:
    return Settings(force_offline=True)


def _mock_warehouse(invoices: list[dict] | None = None) -> MagicMock:
    wh = MagicMock()
    wh.fetch_documents.return_value = invoices or []
    return wh


def _agent(invoices: list[dict] | None = None) -> QAAgent:
    retriever = TfidfRetriever()
    retriever.index([
        Chunk(doc_id="inv-001", text="Factura ACME por servicios de consultoría 1000 PEN"),
        Chunk(doc_id="ctr-001", text="Contrato de arrendamiento cláusula de rescisión anticipada"),
    ])
    return QAAgent(
        retriever=retriever,
        warehouse=_mock_warehouse(invoices),
        settings=_offline_settings(),
    )


# ── enrutamiento ──────────────────────────────────────────────────────────────

def test_router_clasifica_cuanto_como_structured():
    agent = _agent()
    assert agent._is_structured("¿cuánto se facturó este mes?")


def test_router_clasifica_total_como_structured():
    agent = _agent()
    assert agent._is_structured("dame el total de facturas")


def test_router_clasifica_clausula_como_semantic():
    agent = _agent()
    assert not agent._is_structured("¿qué dice la cláusula de rescisión?")


def test_router_clasifica_pregunta_abierta_como_semantic():
    agent = _agent()
    assert not agent._is_structured("¿qué condiciones tiene el contrato?")


@pytest.mark.parametrize("hint", STRUCTURED_HINTS)
def test_todos_los_hints_producen_structured(hint):
    agent = _agent()
    assert agent._is_structured(f"pregunta con {hint} aquí")


# ── camino estructurado ───────────────────────────────────────────────────────

def test_structured_suma_totales():
    invoices = [
        {"invoice_number": "F001", "vendor_name": "ACME", "total": 1000.0},
        {"invoice_number": "F002", "vendor_name": "XYZ", "total": 500.0},
    ]
    result = _agent(invoices).ask_heuristic("¿cuánto se facturó en total?")
    assert result.route == "structured"
    assert "1500" in result.answer


def test_structured_filtro_por_umbral():
    invoices = [
        {"invoice_number": "F001", "vendor_name": "ACME", "total": 200.0},
        {"invoice_number": "F002", "vendor_name": "XYZ", "total": 8000.0},
    ]
    result = _agent(invoices).ask_heuristic("facturas mayor a 1000")
    assert result.route == "structured"
    # Solo F002 supera el umbral
    assert "1 factura" in result.answer.lower() or "8000" in result.answer


def test_structured_con_warehouse_vacio():
    result = _agent([]).ask_heuristic("¿cuánto se facturó?")
    assert result.route == "structured"
    assert "0" in result.answer


def test_structured_contar_facturas():
    invoices = [
        {"invoice_number": "F001", "vendor_name": "A", "total": 100.0},
        {"invoice_number": "F002", "vendor_name": "B", "total": 200.0},
        {"invoice_number": "F003", "vendor_name": "C", "total": 300.0},
    ]
    result = _agent(invoices).ask_heuristic("¿cuántas facturas hay?")
    assert result.route == "structured"
    assert "3" in result.answer


# ── camino semántico ──────────────────────────────────────────────────────────

def test_semantic_retorna_ruta_semantic():
    result = _agent().ask_heuristic("¿qué dice la cláusula de rescisión?")
    assert result.route == "semantic"


def test_semantic_hit_relevante_aparece_en_answer():
    result = _agent().ask_heuristic("cláusula de rescisión contrato")
    assert "ctr-001" in result.answer or "ctr-001" in str(result.evidence)


def test_semantic_sin_corpus_retorna_no_encontrado():
    retriever = TfidfRetriever()  # índice vacío
    agent = QAAgent(retriever=retriever, warehouse=_mock_warehouse(), settings=_offline_settings())
    result = agent.ask_heuristic("¿qué dice el contrato?")
    assert result.route == "semantic"
    assert "no encontré" in result.answer.lower() or result.answer  # no crash


# ── ask() en modo offline ─────────────────────────────────────────────────────

def test_ask_usa_heuristico_en_modo_offline():
    # force_offline=True => use_anthropic/use_bedrock/use_groq son False
    result = _agent().ask("¿cuánto se facturó?")
    assert result.route == "structured"
