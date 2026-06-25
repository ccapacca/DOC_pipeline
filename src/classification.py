"""Clasificación de tipo de documento (factura / contrato / reporte).

Es el nodo de ruteo del pipeline: decide qué esquema usar para extraer.

  * Offline: clasificador heurístico por palabras clave (sin modelo, corre ya).
  * Producción: tu modelo fine-tuneado (xlm-roberta / LayoutLMv3) cargado vía
    Hugging Face. Ver training/classifier/train.py.
"""
from __future__ import annotations

import abc
import re
from dataclasses import dataclass

from schemas.base import DocumentType
from src.config import SETTINGS, Settings


@dataclass
class ClassificationResult:
    document_type: DocumentType
    confidence: float
    scores: dict[str, float]


class BaseClassifier(abc.ABC):
    name = "base"

    @abc.abstractmethod
    def classify(self, text: str) -> ClassificationResult: ...


class HeuristicClassifier(BaseClassifier):
    """Clasificador por palabras clave. Útil como fallback y baseline medible."""

    name = "heuristic"

    KEYWORDS: dict[DocumentType, list[str]] = {
        DocumentType.INVOICE: [
            "factura", "invoice", "ruc", "igv", "subtotal", "total a pagar",
            "n° factura", "comprobante", "monto total", "vencimiento",
        ],
        DocumentType.CONTRACT: [
            "contrato", "contract", "cláusula", "clausula", "arrendador",
            "arrendatario", "partes", "vigencia", "rescisión", "rescision",
            "jurisdicción", "celebran", "objeto del contrato",
        ],
        DocumentType.REPORT: [
            "reporte", "report", "informe", "resumen ejecutivo", "kpi",
            "métrica", "metrica", "periodo", "trimestre", "dashboard",
        ],
    }

    def classify(self, text: str) -> ClassificationResult:
        low = text.lower()
        raw: dict[DocumentType, int] = {}
        for dtype, words in self.KEYWORDS.items():
            raw[dtype] = sum(1 for w in words if re.search(r"\b" + re.escape(w) + r"\b", low))
        total = sum(raw.values())
        if total == 0:
            return ClassificationResult(
                document_type=DocumentType.UNKNOWN,
                confidence=0.0,
                scores={k.value: 0.0 for k in raw},
            )
        scores = {k.value: v / total for k, v in raw.items()}
        best = max(raw, key=raw.get)
        return ClassificationResult(
            document_type=best,
            confidence=scores[best.value],
            scores=scores,
        )


class ModelClassifier(BaseClassifier):
    """Clasificador fine-tuneado servido con transformers.

    Carga un modelo de secuencia (ej. xlm-roberta-base afinado). Requiere
    `transformers` + pesos descargables; corre en tu entorno, no en el sandbox.
    """

    name = "model"

    def __init__(self, settings: Settings = SETTINGS):
        from transformers import pipeline  # import perezoso

        self.pipe = pipeline(
            "text-classification",
            model=settings.classifier_model_path,
            truncation=True,
            max_length=512,
        )
        # Mapea las etiquetas del modelo a DocumentType (ajusta a tu entrenamiento)
        self.label_map = {
            "invoice": DocumentType.INVOICE,
            "contract": DocumentType.CONTRACT,
            "report": DocumentType.REPORT,
            "LABEL_0": DocumentType.INVOICE,
            "LABEL_1": DocumentType.CONTRACT,
            "LABEL_2": DocumentType.REPORT,
        }

    def classify(self, text: str) -> ClassificationResult:
        out = self.pipe(text[:4000])[0]
        label = out["label"]
        dtype = self.label_map.get(label, DocumentType.UNKNOWN)
        return ClassificationResult(
            document_type=dtype,
            confidence=float(out["score"]),
            scores={label: float(out["score"])},
        )


def get_classifier(settings: Settings = SETTINGS) -> BaseClassifier:
    if settings.classifier_model_path and not settings.force_offline:
        try:
            return ModelClassifier(settings)
        except Exception as exc:  # noqa: BLE001
            print(f"[classifier] Modelo no disponible ({exc}); usando heurístico.")
    return HeuristicClassifier()
