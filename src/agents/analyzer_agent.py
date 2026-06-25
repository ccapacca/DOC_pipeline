"""
Agente 2: Analizador de ventas farmacéuticas.
Recibe datos extraídos de boletas y genera un resumen analítico estructurado.
"""
from __future__ import annotations

import os
from crewai import Agent, LLM, Task

from src.medications_db import obtener_medicamento, resumen_por_categoria


def _llm() -> LLM:
    return LLM(
        model="groq/llama-3.3-70b-versatile",
        api_key=os.environ.get("GROQ_API_KEY"),
        temperature=0.2,
    )


def crear_agente_analizador() -> Agent:
    return Agent(
        role="Analizador de Ventas Farmacéuticas",
        goal=(
            "Generar resúmenes ejecutivos: top medicamentos por volumen e ingresos, "
            "alertas de stock bajo, análisis por categoría terapéutica y márgenes."
        ),
        backstory=(
            "Eres un analista de datos farmacéuticos con experiencia en farmacias retail peruanas. "
            "Conoces los márgenes típicos del sector, identificas patrones de consumo y detectas "
            "oportunidades de mejora. Presentas hallazgos de forma clara y accionable."
        ),
        llm=_llm(),
        verbose=True,
        allow_delegation=False,
    )


def crear_tarea_analizador(agent: Agent, datos_extraidos: str) -> Task:
    categorias = resumen_por_categoria()
    ctx_categorias = "\n".join(
        f"  - {cat}: {d['medicamentos']} productos, stock total {d['stock_total']} uds, "
        f"ingreso potencial S/ {d['ingreso_potencial']}"
        for cat, d in categorias.items()
    )

    return Task(
        description=f"""
Analiza los siguientes datos de ventas farmacéuticas:

DATOS EXTRAÍDOS DE BOLETAS:
{datos_extraidos}

CONTEXTO DEL INVENTARIO POR CATEGORÍA:
{ctx_categorias}

Genera un RESUMEN EJECUTIVO en JSON con:
{{
  "top_medicamentos": [
    {{"nombre": "...", "unidades_vendidas": X, "ingresos": Y, "categoria": "..."}}
  ],
  "alertas_stock_bajo": [
    {{"nombre": "...", "stock_actual": X, "umbral_critico": 20}}
  ],
  "ingresos_por_categoria": {{
    "Antibiótico": {{"ingresos": X, "unidades": Y}},
    ...
  }},
  "margen_promedio_porcentaje": X,
  "total_ingresos_analizados": X,
  "medicamentos_sin_movimiento": ["..."],
  "observaciones": ["..."]
}}

Reglas:
- Stock bajo = menos de 50 unidades
- Ordena top_medicamentos por ingresos (mayor primero)
- Incluye máximo 5 en top_medicamentos
""",
        agent=agent,
        expected_output="JSON con resumen analítico: tops, alertas, ingresos por categoría y observaciones",
    )
