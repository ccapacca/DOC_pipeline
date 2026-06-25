"""
Agente 3: Estratega de negocio farmacéutico.
Genera recomendaciones accionables usando análisis + búsqueda vectorial en ChromaDB.
"""
from __future__ import annotations

import os
from crewai import Agent, LLM, Task

from src.vector_store import MedicationVectorStore


def _llm() -> LLM:
    return LLM(
        model="groq/llama-3.3-70b-versatile",
        api_key=os.environ.get("GROQ_API_KEY"),
        temperature=0.4,
    )


def crear_agente_insights() -> Agent:
    return Agent(
        role="Estratega de Negocio Farmacéutico",
        goal=(
            "Generar recomendaciones concretas y priorizadas: reabastecimiento urgente, "
            "oportunidades de bundling, estrategias de cross-selling y alertas de precio."
        ),
        backstory=(
            "Eres un estratega de negocio farmacéutico con experiencia en cadenas retail peruanas. "
            "Conoces las combinaciones de medicamentos que van juntos (antibiótico + probiótico, "
            "AINE + protector gástrico), los márgenes del sector y cómo maximizar el ticket promedio. "
            "Tus recomendaciones son concretas, priorizadas y listas para implementar hoy."
        ),
        llm=_llm(),
        verbose=True,
        allow_delegation=False,
    )


def crear_tarea_insights(agent: Agent, resumen_analisis: str) -> Task:
    # Enriquecer con búsqueda vectorial
    vs = MedicationVectorStore()

    antibioticos = vs.buscar("antibiótico infección bacteriana", n_results=3)
    anti_inflam  = vs.buscar("antiinflamatorio dolor articular", n_results=3)
    bajo_stock   = vs.medicamentos_bajo_stock(umbral=80)

    ctx_vectorial = (
        f"Antibióticos relacionados (ChromaDB):\n"
        + "\n".join(f"  - {r['id']}: {r['metadata']}" for r in antibioticos)
        + f"\n\nAntiinflamatorios relacionados (ChromaDB):\n"
        + "\n".join(f"  - {r['id']}: {r['metadata']}" for r in anti_inflam)
        + f"\n\nMedicamentos con stock bajo (<80 uds):\n"
        + "\n".join(f"  - {r['id']}: stock={r.get('stock','?')}" for r in bajo_stock)
    )

    return Task(
        description=f"""
Basándote en este análisis de ventas:

RESUMEN ANALÍTICO:
{resumen_analisis}

CONTEXTO DE BÚSQUEDA VECTORIAL (ChromaDB):
{ctx_vectorial}

Genera un REPORTE EJECUTIVO DE RECOMENDACIONES en JSON:
{{
  "prioridad_alta": [
    {{
      "tipo": "REABASTECIMIENTO",
      "accion": "Pedir 200 unidades de Azitromicina 500mg esta semana",
      "razon": "Stock en 45 uds, tendencia de venta alta",
      "impacto_estimado": "S/ 1,400 en ingresos potenciales"
    }}
  ],
  "oportunidades_bundling": [
    {{
      "combo": ["Amoxicilina 500mg", "Omeprazol 20mg"],
      "razon": "Antibióticos siempre se acompañan de protector gástrico",
      "precio_sugerido_combo": "S/ 21.50",
      "ahorro_cliente": "10%"
    }}
  ],
  "cross_selling": [
    {{
      "producto_principal": "Ciprofloxacino 500mg",
      "sugerencia": "Ofrecer Ranitidina 150mg",
      "script_vendedor": "¿Le gustaría algo para proteger el estómago con el antibiótico?"
    }}
  ],
  "alertas_precio": [
    {{
      "medicamento": "Azitromicina 500mg",
      "precio_actual": "S/ 35.00",
      "precio_sugerido": "S/ 38.00",
      "justificacion": "Alta demanda, margen bajo"
    }}
  ],
  "resumen_ejecutivo": "Párrafo de 2-3 oraciones con lo más importante"
}}

Sé específico con números y acciones concretas. Prioriza por impacto económico.
""",
        agent=agent,
        expected_output="Reporte JSON con recomendaciones priorizadas: reabastecimiento, bundling, cross-selling y precios",
    )
