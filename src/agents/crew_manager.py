"""
Orquestador CrewAI: coordina Extractor → Analizador → Insights en pipeline secuencial.
"""
from __future__ import annotations

import json
import os
import re

from crewai import Crew, Process

# Groq doesn't support cache_breakpoint — strip it before litellm sends it
try:
    import litellm as _litellm
    _orig_completion = _litellm.completion

    def _patched_completion(*args, **kwargs):
        for msg in kwargs.get("messages", []):
            msg.pop("cache_breakpoint", None)
        return _orig_completion(*args, **kwargs)

    _litellm.completion = _patched_completion
except Exception:
    pass

from src.agents.extractor_agent import crear_agente_extractor, crear_tarea_extractor
from src.agents.analyzer_agent import crear_agente_analizador, crear_tarea_analizador
from src.agents.insights_agent import crear_agente_insights, crear_tarea_insights


def _extraer_json(texto: str) -> dict:
    """Intenta parsear JSON desde la salida del agente (tolera texto extra)."""
    texto = str(texto)
    # Buscar bloque JSON entre llaves
    m = re.search(r"\{[\s\S]*\}", texto)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return {"raw": texto}


class CrewManager:
    """
    Pipeline de 3 agentes agenticos para análisis de ventas farmacéuticas.

    Flujo:
        1. Agente Extractor  → Estructura los datos de la boleta
        2. Agente Analizador → Genera resumen analítico
        3. Agente Insights   → Produce recomendaciones de negocio
    """

    def __init__(self) -> None:
        # Asegurar que la API key está disponible
        if not os.environ.get("GROQ_API_KEY"):
            from dotenv import load_dotenv
            load_dotenv()

        self.agente_extractor  = crear_agente_extractor()
        self.agente_analizador = crear_agente_analizador()
        self.agente_insights   = crear_agente_insights()

    def procesar_boleta(self, texto_boleta: str) -> dict:
        """
        Ejecuta el pipeline completo sobre el texto de una boleta.
        Retorna dict con los tres resultados más metadata.
        """
        # ── Tarea 1: Extracción ────────────────────────────────────────────────
        tarea_extractor = crear_tarea_extractor(self.agente_extractor, texto_boleta)

        # Crew solo con el extractor para obtener su output primero
        crew_extractor = Crew(
            agents=[self.agente_extractor],
            tasks=[tarea_extractor],
            process=Process.sequential,
            verbose=False,
        )
        resultado_extractor = crew_extractor.kickoff()
        datos_extraidos = str(resultado_extractor)

        # ── Tarea 2: Análisis ─────────────────────────────────────────────────
        tarea_analizador = crear_tarea_analizador(self.agente_analizador, datos_extraidos)

        crew_analizador = Crew(
            agents=[self.agente_analizador],
            tasks=[tarea_analizador],
            process=Process.sequential,
            verbose=False,
        )
        resultado_analizador = crew_analizador.kickoff()
        resumen_analisis = str(resultado_analizador)

        # ── Tarea 3: Insights ─────────────────────────────────────────────────
        tarea_insights = crear_tarea_insights(self.agente_insights, resumen_analisis)

        crew_insights = Crew(
            agents=[self.agente_insights],
            tasks=[tarea_insights],
            process=Process.sequential,
            verbose=False,
        )
        resultado_insights = crew_insights.kickoff()

        return {
            "extraccion":  _extraer_json(datos_extraidos),
            "analisis":    _extraer_json(resumen_analisis),
            "insights":    _extraer_json(str(resultado_insights)),
            "raw": {
                "extractor":  datos_extraidos,
                "analizador": resumen_analisis,
                "insights":   str(resultado_insights),
            },
        }

    def analizar_multiples(self, boletas: list[str]) -> list[dict]:
        """Procesa múltiples boletas en secuencia."""
        return [self.procesar_boleta(b) for b in boletas]

    def procesar_boleta_con_streaming(
        self,
        texto_boleta: str,
        callback=None,
    ) -> dict:
        """
        Igual que procesar_boleta() pero invoca callback(agente, evento, contenido)
        en cada paso intermedio de los agentes.

        callback firma: (agente: str, evento: str, contenido: str) -> None
            evento ∈ {"inicio", "pensando", "completado"}
        """
        def _emit(agente: str, evento: str, contenido: str = "") -> None:
            if callback:
                try:
                    callback(agente, evento, contenido)
                except Exception:
                    pass

        def _step_cb(agente_nombre: str):
            def _cb(step):
                # CrewAI step puede ser AgentAction, ToolResult, AgentFinish, etc.
                # Extraemos texto de forma defensiva.
                contenido = ""
                for attr in ("text", "log", "thought", "output", "result"):
                    val = getattr(step, attr, None)
                    if val:
                        contenido = str(val)[:600]
                        break
                _emit(agente_nombre, "pensando", contenido)
            return _cb

        # ── Tarea 1: Extracción ──────────────────────────────────────────────
        _emit("Extractor", "inicio", "Leyendo boleta y extrayendo datos...")
        tarea_extractor = crear_tarea_extractor(self.agente_extractor, texto_boleta)
        crew_extractor = Crew(
            agents=[self.agente_extractor],
            tasks=[tarea_extractor],
            process=Process.sequential,
            verbose=False,
            step_callback=_step_cb("Extractor"),
        )
        resultado_extractor = crew_extractor.kickoff()
        datos_extraidos = str(resultado_extractor)
        _emit("Extractor", "completado", datos_extraidos[:400])

        # ── Tarea 2: Análisis ────────────────────────────────────────────────
        _emit("Analizador", "inicio", "Generando resumen analítico...")
        tarea_analizador = crear_tarea_analizador(self.agente_analizador, datos_extraidos)
        crew_analizador = Crew(
            agents=[self.agente_analizador],
            tasks=[tarea_analizador],
            process=Process.sequential,
            verbose=False,
            step_callback=_step_cb("Analizador"),
        )
        resultado_analizador = crew_analizador.kickoff()
        resumen_analisis = str(resultado_analizador)
        _emit("Analizador", "completado", resumen_analisis[:400])

        # ── Tarea 3: Insights ────────────────────────────────────────────────
        _emit("Estratega", "inicio", "Generando recomendaciones de negocio...")
        tarea_insights = crear_tarea_insights(self.agente_insights, resumen_analisis)
        crew_insights = Crew(
            agents=[self.agente_insights],
            tasks=[tarea_insights],
            process=Process.sequential,
            verbose=False,
            step_callback=_step_cb("Estratega"),
        )
        resultado_insights = crew_insights.kickoff()
        salida_insights = str(resultado_insights)
        _emit("Estratega", "completado", salida_insights[:400])

        return {
            "extraccion": _extraer_json(datos_extraidos),
            "analisis":   _extraer_json(resumen_analisis),
            "insights":   _extraer_json(salida_insights),
            "raw": {
                "extractor":  datos_extraidos,
                "analizador": resumen_analisis,
                "insights":   salida_insights,
            },
        }
