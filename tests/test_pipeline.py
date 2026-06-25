"""Tests del pipeline (corren en modo offline, sin AWS/GPU)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

os.environ["FORCE_OFFLINE"] = "1"  # garantizar fallbacks offline en los tests

from schemas import DocumentType  # noqa: E402
from schemas.invoice import Invoice, LineItem  # noqa: E402
from src.classification import HeuristicClassifier  # noqa: E402
from src.extraction import HeuristicExtractor  # noqa: E402
from src.pii import mask_text  # noqa: E402
from src.validation import Route, Severity, validate  # noqa: E402

INVOICE_TEXT = """FACTURA ELECTRONICA
N° Factura: F001-00012345
Fecha de emisión: 2025-03-14
Vencimiento: 2025-04-13
Emisor: Comercializadora Andina S.A.C.
RUC: 20123456789
Cliente: Tiendas del Sur E.I.R.L.
Moneda: PEN

Detalle:
1 | Servicio de consultoría | 2 | 1500.00 | 3000.00

Subtotal: 3000.00
IGV (18%): 540.00
Total a pagar: 3540.00
"""


def _meta(doc, dtype):
    from schemas.base import ExtractionMeta

    doc.meta = ExtractionMeta(source_uri="x", document_type=dtype, overall_confidence=0.9)
    return doc


def test_classifier_detects_invoice():
    res = HeuristicClassifier().classify(INVOICE_TEXT)
    assert res.document_type == DocumentType.INVOICE
    assert res.confidence > 0


def test_heuristic_extraction_fields():
    doc = HeuristicExtractor().extract(INVOICE_TEXT, DocumentType.INVOICE, "x")
    assert isinstance(doc, Invoice)
    assert doc.invoice_number == "F001-00012345"
    assert doc.subtotal == 3000.0
    assert doc.tax == 540.0
    assert doc.total == 3540.0
    assert len(doc.line_items) == 1


def test_validation_passes_consistent_invoice():
    doc = HeuristicExtractor().extract(INVOICE_TEXT, DocumentType.INVOICE, "x")
    _meta(doc, DocumentType.INVOICE)
    result = validate(doc)
    assert result.passed
    assert result.route == Route.LOAD


def test_validation_catches_inconsistent_total():
    doc = Invoice(
        invoice_number="F1", vendor_name="ACME", subtotal=100.0, tax=18.0, total=999.0,
        line_items=[LineItem(description="x", quantity=1, unit_price=100, amount=100)],
    )
    _meta(doc, DocumentType.INVOICE)
    result = validate(doc)
    assert not result.passed
    assert result.route == Route.REVIEW
    assert any(i.severity == Severity.ERROR and i.field == "total" for i in result.issues)


def test_pii_masking():
    rep = mask_text("Contacto: juan@empresa.com RUC: 20123456789")
    assert "[EMAIL_REDACTED]" in rep.masked_text
    assert rep.findings.get("email") == 1


def test_end_to_end_offline():
    from data.synthetic.generate import generate
    from src.config import Settings
    from src.pipeline import DocumentPipeline

    with tempfile.TemporaryDirectory() as tmp:
        gt = generate(tmp, invoices=3, contracts=2, reports=2, seed=7, bad_invoices=1)
        settings = Settings(force_offline=True, sqlite_path=str(Path(tmp) / "wh.db"))
        pipeline = DocumentPipeline(settings)
        pdfs = sorted(str(p) for p in Path(tmp).glob("*.pdf"))
        summary = pipeline.run(pdfs)

        # todos procesados sin error
        assert all(r.error is None for r in summary.results)
        # clasificación perfecta esperada en datos sintéticos
        correct = sum(
            1 for r in summary.results
            if r.document_type.value == gt[Path(r.source_uri).name]["document_type"]
        )
        assert correct == len(pdfs)
        # la factura inconsistente debe ir a revisión
        assert summary.reconciliation.review >= 1

        # el agente responde una consulta estructurada
        agent = pipeline.make_agent()
        ans = agent.ask("¿Cuánto se facturó en total?")
        assert ans.route == "structured"


def test_scorecard_runs():
    from data.synthetic.generate import generate
    from eval.scorecard import evaluate_results
    from src.config import Settings
    from src.pipeline import DocumentPipeline

    with tempfile.TemporaryDirectory() as tmp:
        gt = generate(tmp, invoices=3, contracts=1, reports=1, seed=11, bad_invoices=0)
        settings = Settings(force_offline=True, sqlite_path=str(Path(tmp) / "wh.db"))
        pipeline = DocumentPipeline(settings)
        pdfs = sorted(str(p) for p in Path(tmp).glob("*.pdf"))
        summary = pipeline.run(pdfs)
        card = evaluate_results(summary.results, gt)
        assert card.n_docs == len(pdfs)
        assert card.classification_accuracy == 1.0
        assert card.macro_f1 > 0.8


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
