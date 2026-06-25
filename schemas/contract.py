"""Esquema de Contrato."""
from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field

from schemas.base import BaseDocument


class Party(BaseModel):
    name: str
    role: Optional[str] = Field(default=None, description="ej. 'Arrendador', 'Cliente', 'Proveedor'")
    tax_id: Optional[str] = None


class Contract(BaseDocument):
    contract_id: str = Field(description="Número o identificador del contrato")
    title: Optional[str] = Field(default=None)
    parties: list[Party] = Field(default_factory=list)
    effective_date: Optional[date] = Field(default=None, description="Fecha de inicio de vigencia")
    expiration_date: Optional[date] = Field(default=None, description="Fecha de fin de vigencia")
    contract_value: Optional[float] = Field(default=None, ge=0)
    currency: Optional[str] = Field(default="PEN")
    governing_law: Optional[str] = Field(default=None, description="Jurisdicción / ley aplicable")
    termination_clause: Optional[str] = Field(default=None, description="Resumen de la cláusula de rescisión")
    auto_renewal: Optional[bool] = Field(default=None)
