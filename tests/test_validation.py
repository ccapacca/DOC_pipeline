"""Tests del framework de validación de calidad de datos.

Cubre las tres reglas principales por tipo de documento:
  - Completitud de campos obligatorios
  - Consistencia aritmética (guardarraíl anti-alucinación)
  - Validez de fechas y formatos
"""
from __future__ import annotations

import os
from datetime import date

import pytest

os.environ["FORCE_OFFLINE"] = "1"

from schemas import DocumentType
from schemas.base import ExtractionMeta
from schemas.contract import Contract, Party
from schemas.invoice import Invoice, LineItem
from schemas.report import Report
from src.validation import Route, Severity, ValidationIssue, validate


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _meta(doc, dtype: DocumentType):
    doc.meta = ExtractionMeta(source_uri="test://x", document_type=dtype, overall_confidence=0.9)
    return doc


def _invoice(**kwargs) -> Invoice:
    defaults = dict(
        invoice_number="F001-00001",
        vendor_name="ACME S.A.C.",
        subtotal=1000.0,
        tax=180.0,
        total=1180.0,
        line_items=[LineItem(description="Servicio", quantity=1, unit_price=1000.0, amount=1000.0)],
    )
    defaults.update(kwargs)
    doc = Invoice(**defaults)
    return _meta(doc, DocumentType.INVOICE)


def _contract(**kwargs) -> Contract:
    defaults = dict(
        contract_id="CTR-001",
        parties=[
            Party(name="Empresa A", role="Proveedor"),
            Party(name="Empresa B", role="Cliente"),
        ],
        effective_date=date(2024, 1, 1),
        expiration_date=date(2025, 1, 1),
    )
    defaults.update(kwargs)
    doc = Contract(**defaults)
    return _meta(doc, DocumentType.CONTRACT)


def _report(**kwargs) -> Report:
    defaults = dict(
        report_id="RPT-001",
        title="Reporte Trimestral",
        period_start=date(2024, 1, 1),
        period_end=date(2024, 3, 31),
    )
    defaults.update(kwargs)
    doc = Report(**defaults)
    return _meta(doc, DocumentType.REPORT)


# ── Factura: camino feliz ─────────────────────────────────────────────────────

def test_factura_valida_pasa():
    result = validate(_invoice())
    assert result.passed
    assert result.route == Route.LOAD
    assert result.errors == []


# ── Factura: completitud ──────────────────────────────────────────────────────

def test_factura_sin_numero_va_a_revision():
    result = validate(_invoice(invoice_number=""))
    assert not result.passed
    assert result.route == Route.REVIEW
    assert any(i.field == "invoice_number" and i.severity == Severity.ERROR for i in result.issues)


def test_factura_sin_vendor_va_a_revision():
    result = validate(_invoice(vendor_name=""))
    assert not result.passed
    assert any(i.field == "vendor_name" and i.severity == Severity.ERROR for i in result.issues)


def test_factura_sin_fecha_emision_es_warning():
    result = validate(_invoice(issue_date=None))
    assert any(i.field == "issue_date" and i.severity == Severity.WARNING for i in result.issues)
    # warning solo no bloquea el envío al warehouse
    assert result.route == Route.LOAD


# ── Factura: consistencia aritmética (anti-alucinación) ──────────────────────

def test_total_incorrecto_genera_error():
    # subtotal=1000, tax=180, total=999 → no cuadra
    result = validate(_invoice(subtotal=1000.0, tax=180.0, total=999.0))
    assert not result.passed
    assert any(i.field == "total" and i.severity == Severity.ERROR for i in result.issues)


def test_total_dentro_de_tolerancia_pasa():
    # 2% de tolerancia: total esperado=1180, desviación=0.01 → pasa
    result = validate(_invoice(subtotal=1000.0, tax=180.0, total=1180.01))
    assert result.passed


def test_suma_items_distinta_de_subtotal_es_warning():
    items = [LineItem(description="A", quantity=1, unit_price=500.0, amount=500.0)]
    # subtotal=1000 pero suma de ítems=500
    result = validate(_invoice(subtotal=1000.0, tax=180.0, total=1180.0, line_items=items))
    assert any(i.field == "line_items" and i.severity == Severity.WARNING for i in result.issues)


def test_cantidad_por_precio_distinto_de_monto_es_warning():
    # quantity*unit_price = 2*500 = 1000, pero amount=800 → diferencia del 20% > tolerancia del 2%
    items = [LineItem(description="A", quantity=2, unit_price=500.0, amount=800.0)]
    result = validate(_invoice(
        subtotal=800.0, tax=144.0, total=944.0, line_items=items
    ))
    assert any("line_items[0].amount" in i.field for i in result.issues)


# ── Factura: validez de fechas ────────────────────────────────────────────────

def test_vencimiento_anterior_a_emision_es_error():
    result = validate(_invoice(
        issue_date=date(2024, 6, 1),
        due_date=date(2024, 1, 1),   # anterior a la emisión
    ))
    assert any(i.field == "due_date" and i.severity == Severity.ERROR for i in result.issues)


def test_vencimiento_posterior_a_emision_pasa():
    result = validate(_invoice(
        issue_date=date(2024, 1, 1),
        due_date=date(2024, 6, 1),
    ))
    assert result.passed


# ── Factura: validez de campos ────────────────────────────────────────────────

def test_ruc_no_numerico_es_warning():
    result = validate(_invoice(vendor_tax_id="20ABC456789"))
    assert any(i.field == "vendor_tax_id" and i.severity == Severity.WARNING for i in result.issues)


def test_ruc_numerico_no_genera_warning():
    result = validate(_invoice(vendor_tax_id="20123456789"))
    assert not any(i.field == "vendor_tax_id" for i in result.issues)


# ── Contrato: completitud ─────────────────────────────────────────────────────

def test_contrato_valido_pasa():
    result = validate(_contract())
    assert result.passed
    assert result.route == Route.LOAD


def test_contrato_sin_id_va_a_revision():
    result = validate(_contract(contract_id=""))
    assert not result.passed
    assert any(i.field == "contract_id" and i.severity == Severity.ERROR for i in result.issues)


def test_contrato_con_una_sola_parte_es_warning():
    result = validate(_contract(parties=[Party(name="Empresa A", role="Proveedor")]))
    assert any(i.field == "parties" and i.severity == Severity.WARNING for i in result.issues)


# ── Contrato: validez de fechas ───────────────────────────────────────────────

def test_contrato_vigencia_fin_anterior_a_inicio_es_error():
    result = validate(_contract(
        effective_date=date(2025, 1, 1),
        expiration_date=date(2024, 1, 1),
    ))
    assert not result.passed
    assert any(i.field == "expiration_date" and i.severity == Severity.ERROR for i in result.issues)


# ── Reporte: completitud y fechas ─────────────────────────────────────────────

def test_reporte_valido_pasa():
    result = validate(_report())
    assert result.passed


def test_reporte_sin_titulo_va_a_revision():
    result = validate(_report(title=""))
    assert not result.passed
    assert any(i.field == "title" and i.severity == Severity.ERROR for i in result.issues)


def test_reporte_periodo_fin_anterior_a_inicio_es_error():
    result = validate(_report(
        period_start=date(2024, 6, 1),
        period_end=date(2024, 1, 1),
    ))
    assert not result.passed
    assert any(i.field == "period_end" and i.severity == Severity.ERROR for i in result.issues)


# ── Confianza penalizada por hallazgos ────────────────────────────────────────

def test_confianza_baja_con_errores():
    # Un error resta 0.4 de la confianza base (0.9) → 0.5
    result = validate(_invoice(invoice_number=""))
    assert result.confidence < 0.9


def test_confianza_alta_sin_incidencias():
    result = validate(_invoice())
    assert result.confidence >= 0.75


def test_confianza_baja_fuerza_revision_aunque_no_haya_errores():
    # Confianza base muy baja (0.5) con un warning → penalizada por debajo del umbral
    doc = _invoice()
    doc.meta.overall_confidence = 0.5
    doc.issue_date = None   # genera 1 WARNING (-0.1) → confianza = 0.40 < 0.75
    result = validate(doc)
    assert result.route == Route.REVIEW
