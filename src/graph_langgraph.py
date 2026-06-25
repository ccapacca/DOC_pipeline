r"""Sub-loop de extracción/validación modelado con LangGraph (producción).

LangGraph aporta justo lo que un loop lineal no: estado explícito, ciclos,
reintentos y human-in-the-loop. Aquí el grafo es:

    extract --> validate --> (ok?) --> END(load)
                         \--> (errores y quedan reintentos) --> extract (con feedback)
                         \--> (sin reintentos) --> human_review --> END

Requiere `langgraph` + un extractor LLM configurado. Se integra como el "nodo de
extracción" dentro del Step Functions macro (ver infra/template.yaml).
"""
from __future__ import annotations

from typing import Optional, TypedDict

from schemas.base import BaseDocument, DocumentType
from src.config import SETTINGS, Settings
from src.extraction import get_extractor
from src.validation import ValidationResult, validate


class ExtractionState(TypedDict, total=False):
    text: str
    document_type: str
    source_uri: str
    document: Optional[BaseDocument]
    validation: Optional[ValidationResult]
    attempts: int
    max_attempts: int
    route: str


def build_extraction_graph(settings: Settings = SETTINGS):
    """Construye y compila el grafo. Importa langgraph de forma perezosa."""
    from langgraph.graph import END, StateGraph

    extractor = get_extractor(settings)

    def extract_node(state: ExtractionState) -> ExtractionState:
        feedback = ""
        if state.get("validation") and not state["validation"].passed:
            feedback = (
                f"\n\n<correccion>Errores previos: {state['validation'].feedback()}."
                " Corrige esos campos.</correccion>"
            )
        doc = extractor.extract(
            state["text"] + feedback,
            DocumentType(state["document_type"]),
            state.get("source_uri", ""),
        )
        if doc.meta:
            doc.meta.overall_confidence = 0.9
        return {"document": doc, "attempts": state.get("attempts", 0) + 1}

    def validate_node(state: ExtractionState) -> ExtractionState:
        result = validate(state["document"], settings.confidence_threshold)
        return {"validation": result}

    def human_review_node(state: ExtractionState) -> ExtractionState:
        # En producción: encolar en SQS para revisión humana (interrupt de LangGraph).
        return {"route": "review"}

    def route_after_validation(state: ExtractionState) -> str:
        if state["validation"].passed:
            return "load"
        if state.get("attempts", 0) < state.get("max_attempts", 3):
            return "retry"
        return "human"

    graph = StateGraph(ExtractionState)
    graph.add_node("extract", extract_node)
    graph.add_node("validate", validate_node)
    graph.add_node("human_review", human_review_node)
    graph.set_entry_point("extract")
    graph.add_edge("extract", "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validation,
        {"load": END, "retry": "extract", "human": "human_review"},
    )
    graph.add_edge("human_review", END)
    return graph.compile()


def run_extraction_graph(text: str, document_type: str, source_uri: str = "", settings: Settings = SETTINGS):
    app = build_extraction_graph(settings)
    final = app.invoke(
        {
            "text": text,
            "document_type": document_type,
            "source_uri": source_uri,
            "attempts": 0,
            "max_attempts": settings.max_extraction_retries + 1,
        }
    )
    return final
