"""Esquema de Factura."""
from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field

from schemas.base import BaseDocument


class LineItem(BaseModel):
    description: str
    quantity: float = Field(ge=0)
    unit_price: float = Field(ge=0)
    amount: float = Field(ge=0)


class Invoice(BaseDocument):
    invoice_number: Optional[str] = Field(default=None, description="Número/folio de la factura")
    issue_date: Optional[date] = Field(default=None, description="Fecha de emisión (YYYY-MM-DD)")
    due_date: Optional[date] = Field(default=None, description="Fecha de vencimiento")
    vendor_name: Optional[str] = Field(default=None, description="Razón social del emisor")
    vendor_tax_id: Optional[str] = Field(default=None, description="RUC / NIT / Tax ID del emisor")
    customer_name: Optional[str] = Field(default=None)
    currency: str = Field(default="PEN", description="Código de moneda ISO, ej. PEN, USD")
    subtotal: float = Field(default=0.0, ge=0)
    tax: float = Field(default=0.0, ge=0, description="IGV / impuesto total")
    total: float = Field(default=0.0, ge=0)
    line_items: list[LineItem] = Field(default_factory=list)
