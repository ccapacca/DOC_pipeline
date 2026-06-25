"""Registro de esquemas: mapea cada tipo de documento a su modelo Pydantic."""
from __future__ import annotations

from schemas.base import (
    BaseDocument,
    DocumentType,
    ExtractionMeta,
    FieldConfidence,
)
from schemas.contract import Contract, Party
from schemas.invoice import Invoice, LineItem
from schemas.report import Metric, Report

SCHEMA_REGISTRY: dict[DocumentType, type[BaseDocument]] = {
    DocumentType.INVOICE: Invoice,
    DocumentType.CONTRACT: Contract,
    DocumentType.REPORT: Report,
}


def schema_for(document_type: DocumentType | str) -> type[BaseDocument]:
    """Devuelve la clase Pydantic para un tipo de documento."""
    if isinstance(document_type, str):
        document_type = DocumentType(document_type)
    if document_type not in SCHEMA_REGISTRY:
        raise ValueError(f"No hay esquema registrado para {document_type!r}")
    return SCHEMA_REGISTRY[document_type]


__all__ = [
    "BaseDocument",
    "DocumentType",
    "ExtractionMeta",
    "FieldConfidence",
    "Invoice",
    "LineItem",
    "Contract",
    "Party",
    "Report",
    "Metric",
    "SCHEMA_REGISTRY",
    "schema_for",
]
