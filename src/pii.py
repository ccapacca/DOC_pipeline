"""Detección y enmascaramiento de PII.

Facturas y contratos contienen datos personales (correos, RUC/NIT/DNI, teléfonos,
números de cuenta). Antes de persistir o indexar, enmascaramos según política.
Conecta con tu experiencia en gobierno de datos (clasificación + enmascaramiento).

Offline: detección por regex (sin dependencias). En producción puedes reemplazar
por Amazon Comprehend PII o Presidio sin cambiar la interfaz.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Patrones de PII comunes (incluye formatos de Perú/LatAm)
PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone": re.compile(r"\b(?:\+?51)?\s?9\d{8}\b"),  # móvil PE
    "tax_id": re.compile(r"\b(?:RUC|NIT|DNI)\s*[:\-]?\s*\d{8,12}\b", re.IGNORECASE),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"),
}


@dataclass
class PIIReport:
    masked_text: str
    findings: dict[str, int]  # tipo -> nº de coincidencias


def mask_text(text: str, enabled: bool = True) -> PIIReport:
    if not enabled or not text:
        return PIIReport(masked_text=text, findings={})

    findings: dict[str, int] = {}
    masked = text
    for label, pattern in PATTERNS.items():
        matches = pattern.findall(masked)
        if matches:
            findings[label] = len(matches)
            masked = pattern.sub(f"[{label.upper()}_REDACTED]", masked)
    return PIIReport(masked_text=masked, findings=findings)
