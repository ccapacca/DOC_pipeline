"""
Agente 1: Extractor de boletas farmacéuticas.
Lee texto de boleta y devuelve JSON estructurado con medicamentos, precios y cliente.
"""
from __future__ import annotations

import os
from crewai import Agent, LLM, Task


def _llm() -> LLM:
    return LLM(
        model="groq/llama-3.3-70b-versatile",
        api_key=os.environ.get("GROQ_API_KEY"),
        temperature=0.1,
    )


def crear_agente_extractor() -> Agent:
    return Agent(
        role="Extractor de Boletas Farmacéuticas",
        goal=(
            "Extraer con máxima precisión: medicamentos, cantidades, precios unitarios, "
            "subtotales, IGV, total, cliente y fecha de boletas de farmacia."
        ),
        backstory=(
            "Eres un especialista en procesamiento de documentos farmacéuticos con 10 años "
            "de experiencia. Lees boletas electrónicas de farmacias peruanas y extraes "
            "datos estructurados con precisión absoluta. Normalizas nombres de medicamentos "
            "y detectas el cliente, la fecha y todos los importes."
        ),
        llm=_llm(),
        verbose=True,
        allow_delegation=False,
    )


def crear_tarea_extractor(agent: Agent, texto_boleta: str) -> Task:
    return Task(
        description=f"""
Extrae los datos de la siguiente boleta farmacéutica:

---
{texto_boleta}
---

Devuelve ÚNICAMENTE un JSON válido con esta estructura exacta:
{{
  "medicamentos": [
    {{
      "nombre": "Nombre normalizado del medicamento",
      "cantidad": <número entero>,
      "precio_unitario": <número decimal>,
      "subtotal": <número decimal>
    }}
  ],
  "cliente": "Nombre del cliente",
  "fecha": "DD/MM/YYYY",
  "numero_boleta": "DV-XXXXXXXX",
  "subtotal_sin_igv": <número decimal>,
  "igv": <número decimal>,
  "total": <número decimal>
}}

Reglas:
- Normaliza nombres: "Paracetamol 500mg GF" no "PARACETAMOL500 GF"
- Si un campo no está, usa null
- Solo JSON, sin texto adicional
""",
        agent=agent,
        expected_output="JSON válido con medicamentos, cliente, fecha y totales extraídos de la boleta",
    )
