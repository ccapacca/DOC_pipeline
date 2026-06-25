"""Tipos base compartidos por todos los esquemas de documento.

Cada documento extraído es un contrato de datos: el LLM (o el modelo destilado)
debe rellenar estos campos, y la capa de validación verifica que sean coherentes.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    """Tipos de documento que el pipeline sabe clasificar y extraer."""

    INVOICE = "invoice"
    CONTRACT = "contract"
    REPORT = "report"
    UNKNOWN = "unknown"


class FieldConfidence(BaseModel):
    """Confianza a nivel de campo (para self-consistency / human-in-the-loop)."""

    field: str
    value: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)


class ExtractionMeta(BaseModel):
    """Metadatos de la extracción, independientes del tipo de documento."""

    source_uri: str = Field(description="Ruta/URI del documento original")
    document_type: DocumentType = DocumentType.UNKNOWN
    extractor: str = Field(default="unknown", description="Implementación usada (anthropic|bedrock|distilled|heuristic)")
    ocr_engine: str = Field(default="unknown", description="textract|local")
    overall_confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    field_confidences: list[FieldConfidence] = Field(default_factory=list)
    pii_masked: bool = False


class BaseDocument(BaseModel):
    """Clase base para todos los documentos estructurados."""

    meta: Optional[ExtractionMeta] = None

    model_config = {"extra": "ignore"}
