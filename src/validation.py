"""Framework de calidad de datos (tu fortaleza, reutilizada aquí).

Aplica reglas sobre el documento extraído y decide la ruta:
  * pasa  -> cargar al warehouse
  * falla / baja confianza -> cola de revisión humana

Incluye chequeos DETERMINÍSTICOS que funcionan como guardarraíl anti-alucinación
(ej.: subtotal + impuesto = total). Si la aritmética no cuadra, no confiamos en
la extracción aunque el LLM la haya devuelto con seguridad.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum

from schemas import DocumentType
from schemas.base import BaseDocument
from schemas.contract import Contract
from schemas.invoice import Invoice
from schemas.report import Report

TOLERANCE = 0.02  # 2% de tolerancia en chequeos aritméticos


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"


class Route(str, Enum):
    LOAD = "load"
    REVIEW = "review"


@dataclass
class ValidationIssue:
    dimension: str  # completitud | validez | consistencia | unicidad | referencial
    field: str
    severity: Severity
    message: str


@dataclass
class ValidationResult:
    passed: bool
    route: Route
    confidence: float
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == Severity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == Severity.WARNING]

    def feedback(self) -> str:
        """Texto de feedback para re-promptear al LLM en un reintento."""
        return "; ".join(f"[{i.dimension}/{i.field}] {i.message}" for i in self.errors)


def _approx_equal(a: float, b: float, tol: float = TOLERANCE) -> bool:
    if a is None or b is None:
        return False
    scale = max(abs(a), abs(b), 1.0)
    return abs(a - b) <= tol * scale


# --------------------------------------------------------------------------- #
# Reglas por tipo de documento
# --------------------------------------------------------------------------- #


def _validate_invoice(doc: Invoice) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    # Completitud
    for f in ("invoice_number", "vendor_name"):
        if not getattr(doc, f):
            issues.append(ValidationIssue("completitud", f, Severity.ERROR, "Campo obligatorio vacío"))
    if doc.issue_date is None:
        issues.append(ValidationIssue("completitud", "issue_date", Severity.WARNING, "Sin fecha de emisión"))

    # Consistencia aritmética (guardarraíl anti-alucinación)
    if not _approx_equal(doc.total, doc.subtotal + doc.tax):
        issues.append(
            ValidationIssue(
                "consistencia", "total", Severity.ERROR,
                f"total ({doc.total}) != subtotal ({doc.subtotal}) + impuesto ({doc.tax})",
            )
        )
    if doc.line_items:
        items_sum = sum(li.amount for li in doc.line_items)
        if not _approx_equal(items_sum, doc.subtotal):
            issues.append(
                ValidationIssue(
                    "consistencia", "line_items", Severity.WARNING,
                    f"suma de ítems ({items_sum:.2f}) != subtotal ({doc.subtotal})",
                )
            )
        for idx, li in enumerate(doc.line_items):
            if not _approx_equal(li.amount, li.quantity * li.unit_price):
                issues.append(
                    ValidationIssue(
                        "consistencia", f"line_items[{idx}].amount", Severity.WARNING,
                        "cantidad * precio_unitario != monto",
                    )
                )

    # Validez
    if doc.due_date and doc.issue_date and doc.due_date < doc.issue_date:
        issues.append(ValidationIssue("validez", "due_date", Severity.ERROR, "Vencimiento anterior a emisión"))
    if doc.vendor_tax_id and not doc.vendor_tax_id.isdigit():
        issues.append(ValidationIssue("validez", "vendor_tax_id", Severity.WARNING, "RUC/NIT con caracteres no numéricos"))

    return issues


def _validate_contract(doc: Contract) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if not doc.contract_id:
        issues.append(ValidationIssue("completitud", "contract_id", Severity.ERROR, "Sin identificador de contrato"))
    if len(doc.parties) < 2:
        issues.append(ValidationIssue("completitud", "parties", Severity.WARNING, "Se esperan al menos 2 partes"))
    if doc.effective_date and doc.expiration_date and doc.expiration_date < doc.effective_date:
        issues.append(ValidationIssue("validez", "expiration_date", Severity.ERROR, "Vigencia fin anterior a inicio"))
    return issues


def _validate_report(doc: Report) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if not doc.title:
        issues.append(ValidationIssue("completitud", "title", Severity.ERROR, "Reporte sin título"))
    if doc.period_start and doc.period_end and doc.period_end < doc.period_start:
        issues.append(ValidationIssue("validez", "period_end", Severity.ERROR, "Periodo fin anterior a inicio"))
    return issues


_DISPATCH = {
    DocumentType.INVOICE: _validate_invoice,
    DocumentType.CONTRACT: _validate_contract,
    DocumentType.REPORT: _validate_report,
}


def validate(doc: BaseDocument, confidence_threshold: float = 0.75) -> ValidationResult:
    """Valida un documento y decide su ruta (cargar vs revisión humana)."""
    dtype = doc.meta.document_type if doc.meta else DocumentType.UNKNOWN
    rule_fn = _DISPATCH.get(dtype)
    issues = rule_fn(doc) if rule_fn else [
        ValidationIssue("validez", "document_type", Severity.ERROR, "Tipo de documento desconocido")
    ]

    n_error = sum(1 for i in issues if i.severity == Severity.ERROR)
    n_warn = sum(1 for i in issues if i.severity == Severity.WARNING)

    # Confianza = confianza del extractor penalizada por hallazgos
    base = doc.meta.overall_confidence if doc.meta else 1.0
    confidence = max(0.0, base - 0.4 * n_error - 0.1 * n_warn)

    passed = n_error == 0 and confidence >= confidence_threshold
    route = Route.LOAD if passed else Route.REVIEW
    return ValidationResult(passed=passed, route=route, confidence=round(confidence, 3), issues=issues)
