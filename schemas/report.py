"""Esquema de Reporte (ej. reporte ejecutivo / operacional)."""
from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field

from schemas.base import BaseDocument


class Metric(BaseModel):
    name: str
    value: float
    unit: Optional[str] = None


class Report(BaseDocument):
    report_id: Optional[str] = Field(default=None)
    title: str
    author: Optional[str] = None
    period_start: Optional[date] = None
    period_end: Optional[date] = None
    department: Optional[str] = None
    summary: Optional[str] = Field(default=None, description="Resumen ejecutivo en 1-2 frases")
    metrics: list[Metric] = Field(default_factory=list)
