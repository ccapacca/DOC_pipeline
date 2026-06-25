"""Q&A agéntico sobre el corpus de documentos.

Un agente que, dada una pregunta en lenguaje natural, decide la herramienta:
  * búsqueda semántica (RAG)  -> preguntas abiertas ("¿qué dice la cláusula...?")
  * consulta estructurada      -> agregados/filtros ("¿cuánto se facturó?", "facturas > 5000")

Esto conecta tu fortaleza en SQL/datos con GenAI: el agente no solo recupera texto,
también razona sobre los campos ya extraídos.

  * Offline: enrutador heurístico + agregaciones en Python (corre ya).
  * Producción: enrutador y NL->SQL con LLM (Anthropic/Bedrock). Ver `ask_llm`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.config import SETTINGS, Settings
from src.rag import BaseRetriever, SearchHit
from src.warehouse import BaseWarehouse


@dataclass
class AgentAnswer:
    answer: str
    route: str  # "structured" | "semantic"
    evidence: list[str] = field(default_factory=list)


STRUCTURED_HINTS = [
    "cuánto", "cuanto", "total", "suma", "promedio", "cuántas", "cuantas",
    "cuántos", "cuantos", "mayor a", "mayores a", "menor a", "más de", "mas de",
    "número de", "numero de", "facturado", "monto",
]


class QAAgent:
    def __init__(
        self,
        retriever: BaseRetriever,
        warehouse: BaseWarehouse,
        settings: Settings = SETTINGS,
    ):
        self.retriever = retriever
        self.warehouse = warehouse
        self.settings = settings

    # ---------------- enrutamiento ----------------
    def _is_structured(self, query: str) -> bool:
        low = query.lower()
        return any(h in low for h in STRUCTURED_HINTS)

    def ask(self, query: str, k: int = 5) -> AgentAnswer:
        """Punto de entrada: usa LLM si está disponible, si no el camino heurístico."""
        if self.settings.use_anthropic() or self.settings.use_bedrock() or self.settings.use_groq():
            try:
                if self.settings.use_groq():
                    return self.ask_llm_groq(query, k=k)
                return self.ask_llm(query, k=k)
            except Exception as exc:  # noqa: BLE001
                print(f"[agent] Camino LLM falló ({exc}); usando heurístico.")
        return self.ask_heuristic(query, k=k)

    # ---------------- camino offline ----------------
    def ask_heuristic(self, query: str, k: int = 5) -> AgentAnswer:
        if self._is_structured(query):
            return self._answer_structured(query)
        return self._answer_semantic(query, k=k)

    def _answer_structured(self, query: str) -> AgentAnswer:
        low = query.lower()
        invoices = self.warehouse.fetch_documents("invoice")

        # filtro por umbral de monto
        threshold = None
        m = re.search(r"(?:mayor(?:es)? a|más de|mas de|>\s*)\s*([\d,.]+)", low)
        if m:
            threshold = float(m.group(1).replace(",", ""))

        # filtro por proveedor
        vendor = None
        mv = re.search(r"proveedor\s+([\w\s\.&-]+?)(?:\?|$|\smayor|\scon)", low)
        if mv:
            vendor = mv.group(1).strip()

        rows = invoices
        if threshold is not None:
            rows = [r for r in rows if float(r.get("total", 0) or 0) > threshold]
        if vendor:
            rows = [r for r in rows if vendor.lower() in (r.get("vendor_name", "") or "").lower()]

        # "cuántas/cuántos/número de" => contar; "cuánto/total/suma" => sumar montos
        low_q = query.lower()
        is_count = any(
            t in low_q for t in ["cuántas", "cuantas", "cuántos", "cuantos", "número de", "numero de"]
        )
        if is_count:
            ans = f"Se encontraron {len(rows)} facturas que cumplen el criterio."
        else:
            total = round(sum(float(r.get("total", 0) or 0) for r in rows), 2)
            ans = f"El total de {len(rows)} factura(s) que cumplen el criterio es {total:.2f} PEN."

        evidence = [
            f"{r.get('invoice_number','?')} | {r.get('vendor_name','?')} | total={r.get('total')}"
            for r in rows[:10]
        ]
        return AgentAnswer(answer=ans, route="structured", evidence=evidence)

    def _answer_semantic(self, query: str, k: int = 5) -> AgentAnswer:
        hits: list[SearchHit] = self.retriever.search(query, k=k)
        if not hits:
            return AgentAnswer(answer="No encontré información relevante en el corpus.", route="semantic")
        top = hits[0]
        ans = (
            f"Según el documento {top.chunk.doc_id} (relevancia {top.score:.2f}): "
            f"{top.chunk.text[:300]}"
        )
        evidence = [f"[{h.chunk.doc_id} | {h.score:.2f}] {h.chunk.text[:160]}" for h in hits]
        return AgentAnswer(answer=ans, route="semantic", evidence=evidence)

    # ---------------- camino producción (Groq) ----------------
    def ask_llm_groq(self, query: str, k: int = 5) -> AgentAnswer:
        from groq import Groq

        client = Groq(api_key=self.settings.groq_api_key)
        route_resp = client.chat.completions.create(
            model=self.settings.groq_model,
            max_tokens=10,
            temperature=0.0,
            messages=[
                {"role": "system", "content": "Clasifica la pregunta como 'structured' (agregados/filtros sobre campos) o 'semantic' (texto libre). Responde solo la palabra."},
                {"role": "user", "content": query},
            ],
        )
        route = route_resp.choices[0].message.content.strip().lower()
        if "structured" in route:
            return self._answer_structured(query)

        hits = self.retriever.search(query, k=k)
        context = "\n\n".join(f"[{h.chunk.doc_id}] {h.chunk.text}" for h in hits)
        answer_resp = client.chat.completions.create(
            model=self.settings.groq_model,
            max_tokens=512,
            temperature=0.0,
            messages=[
                {"role": "system", "content": "Responde usando SOLO el contexto. Cita el doc_id entre corchetes. Si el contexto no alcanza, dilo."},
                {"role": "user", "content": f"Contexto:\n{context}\n\nPregunta: {query}"},
            ],
        )
        return AgentAnswer(answer=answer_resp.choices[0].message.content, route="semantic", evidence=[h.chunk.doc_id for h in hits])

    # ---------------- camino producción (LLM Anthropic) ----------------
    def ask_llm(self, query: str, k: int = 5) -> AgentAnswer:
        """Enrutamiento y síntesis con LLM.

        Estrategia: el LLM decide entre 'structured' y 'semantic'. Si es semantic,
        recuperamos contexto con el retriever y le pedimos responder citando.
        (Implementación de referencia con la API de Anthropic; en producción se
        envuelve en un grafo LangGraph con herramientas SQL + búsqueda.)
        """
        import json

        import anthropic

        client = anthropic.Anthropic(api_key=self.settings.anthropic_api_key)
        route_resp = client.messages.create(
            model=self.settings.anthropic_model,
            max_tokens=10,
            system="Clasifica la pregunta como 'structured' (agregados/filtros sobre campos) "
            "o 'semantic' (texto libre). Responde solo la palabra.",
            messages=[{"role": "user", "content": query}],
        )
        route = "".join(b.text for b in route_resp.content if getattr(b, "type", None) == "text").strip().lower()

        if "structured" in route:
            return self._answer_structured(query)

        hits = self.retriever.search(query, k=k)
        context = "\n\n".join(f"[{h.chunk.doc_id}] {h.chunk.text}" for h in hits)
        answer_resp = client.messages.create(
            model=self.settings.anthropic_model,
            max_tokens=512,
            system="Responde la pregunta usando SOLO el contexto. Cita el doc_id entre corchetes. "
            "Si el contexto no alcanza, dilo.",
            messages=[{"role": "user", "content": f"Contexto:\n{context}\n\nPregunta: {query}"}],
        )
        text = "".join(b.text for b in answer_resp.content if getattr(b, "type", None) == "text")
        return AgentAnswer(answer=text, route="semantic", evidence=[h.chunk.doc_id for h in hits])
