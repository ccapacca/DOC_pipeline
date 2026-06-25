"""Orquestador end-to-end del pipeline (versión ejecutable / offline-friendly).

Flujo por documento:
  OCR -> clasificación -> extracción (con loop validar->reintentar) -> PII masking
  -> validación de calidad -> ruteo (warehouse | revisión humana) -> indexado RAG.

En AWS este flujo lo orquesta Step Functions (ver infra/template.yaml) y el
sub-loop de extracción/validación se modela con LangGraph (ver src/graph_langgraph.py).
Esta clase es la implementación de referencia que corre sin nube.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from schemas.base import BaseDocument, DocumentType
from src.agent import QAAgent
from src.classification import BaseClassifier, get_classifier
from src.config import SETTINGS, Settings
from src.extraction import BaseExtractor, get_extractor
from src.ocr import BaseOCR, get_ocr
from src.pii import PIIReport, mask_text
from src.rag import BaseRetriever, Chunk, chunk_document, get_retriever
from src.validation import Route, ValidationResult, validate
from src.warehouse import BaseWarehouse, ReconciliationReport, get_warehouse, reconcile


@dataclass
class ProcessResult:
    source_uri: str
    document_type: DocumentType
    classifier_confidence: float
    document: BaseDocument | None
    validation: ValidationResult | None
    route: str
    attempts: int
    pii: PIIReport | None
    error: str | None = None
    chunks: list[Chunk] = field(default_factory=list)


@dataclass
class RunSummary:
    results: list[ProcessResult]
    reconciliation: ReconciliationReport
    mode: dict[str, str]


class DocumentPipeline:
    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings
        self.ocr: BaseOCR = get_ocr(settings)
        self.classifier: BaseClassifier = get_classifier(settings)
        self.extractor: BaseExtractor = get_extractor(settings)
        self.retriever: BaseRetriever = get_retriever(settings)
        self.warehouse: BaseWarehouse = get_warehouse(settings)

    # ------------------------------------------------------------------ #
    def _extract_with_retries(
        self, text: str, dtype: DocumentType, source_uri: str
    ) -> tuple[BaseDocument, ValidationResult, int]:
        """Loop extracción->validación con reintentos y feedback (para LLM)."""
        is_llm = self.extractor.name in {"anthropic", "bedrock", "distilled"}
        max_attempts = (self.settings.max_extraction_retries + 1) if is_llm else 1

        last_doc: BaseDocument | None = None
        last_result: ValidationResult | None = None
        prompt_text = text

        for attempt in range(1, max_attempts + 1):
            doc = self._extract_once(prompt_text, dtype, source_uri)
            # confianza base según extractor (el heurístico, al parsear el formato
            # conocido sin errores, es bastante fiable; el LLM aún más)
            if doc.meta:
                doc.meta.overall_confidence = 0.9 if is_llm else 0.85
            result = validate(doc, self.settings.confidence_threshold)
            last_doc, last_result = doc, result
            if result.passed or attempt == max_attempts:
                break
            # re-promptear con el feedback de validación
            prompt_text = (
                f"{text}\n\n<correccion>El intento anterior tuvo errores: "
                f"{result.feedback()}. Corrige esos campos.</correccion>"
            )
        return last_doc, last_result, attempt

    def _extract_once(self, text: str, dtype: DocumentType, source_uri: str) -> BaseDocument:
        """Una extracción; aplica self-consistency si está habilitada (solo LLM)."""
        n = self.settings.self_consistency_samples
        is_llm = self.extractor.name in {"anthropic", "bedrock", "distilled"}
        if not is_llm or n <= 1:
            return self.extractor.extract(text, dtype, source_uri)

        # Self-consistency: N muestras, elegir la de menos errores de validación
        candidates: list[tuple[BaseDocument, int]] = []
        for _ in range(n):
            d = self.extractor.extract(text, dtype, source_uri)
            errs = len(validate(d, self.settings.confidence_threshold).errors)
            candidates.append((d, errs))
        candidates.sort(key=lambda t: t[1])
        best = candidates[0][0]
        # acuerdo de campo total como señal de confianza
        totals = Counter(
            getattr(c[0], "total", None) for c in candidates if hasattr(c[0], "total")
        )
        if best.meta and totals:
            agreement = totals.most_common(1)[0][1] / n
            best.meta.overall_confidence = round(0.6 + 0.4 * agreement, 3)
        return best

    # ------------------------------------------------------------------ #
    def process_document(self, path: str | Path) -> ProcessResult:
        source_uri = str(path)
        try:
            ocr_res = self.ocr.extract_text(path)
        except Exception as exc:  # noqa: BLE001
            return ProcessResult(source_uri, DocumentType.UNKNOWN, 0.0, None, None, "error", 0, None, str(exc))

        cls = self.classifier.classify(ocr_res.text)
        if cls.document_type == DocumentType.UNKNOWN:
            return ProcessResult(
                source_uri, DocumentType.UNKNOWN, cls.confidence, None, None, "review", 0, None,
                "No se pudo clasificar el documento",
            )

        try:
            doc, result, attempts = self._extract_with_retries(ocr_res.text, cls.document_type, source_uri)
        except Exception as exc:  # noqa: BLE001
            return ProcessResult(source_uri, cls.document_type, cls.confidence, None, None, "error", 1, None, str(exc))

        # PII masking del texto que irá al índice RAG
        pii = mask_text(ocr_res.text, enabled=self.settings.mask_pii)
        if doc.meta:
            doc.meta.ocr_engine = ocr_res.engine
            doc.meta.pii_masked = self.settings.mask_pii

        # persistir según la ruta
        self.warehouse.persist(doc, result)

        # preparar chunks para el índice (texto enmascarado)
        chunks = chunk_document(
            doc_id=Path(source_uri).name,
            text=pii.masked_text,
            metadata={"document_type": cls.document_type.value, "source_uri": source_uri},
        )

        return ProcessResult(
            source_uri=source_uri,
            document_type=cls.document_type,
            classifier_confidence=round(cls.confidence, 3),
            document=doc,
            validation=result,
            route=result.route.value,
            attempts=attempts,
            pii=pii,
            chunks=chunks,
        )

    # ------------------------------------------------------------------ #
    def run(self, paths: list[str | Path], expected_invoice_total: float | None = None) -> RunSummary:
        results = [self.process_document(p) for p in paths]

        # indexar todo el corpus de una vez (RAG)
        all_chunks: list[Chunk] = [c for r in results for c in r.chunks]
        if all_chunks:
            self.retriever.index(all_chunks)

        processed = sum(1 for r in results if r.error is None)
        rec = reconcile(self.warehouse, processed=processed, expected_invoice_total=expected_invoice_total)
        return RunSummary(results=results, reconciliation=rec, mode=self.settings.describe_mode())

    def make_agent(self) -> QAAgent:
        return QAAgent(self.retriever, self.warehouse, self.settings)
