"""Generador de documentos sintéticos (facturas, contratos, reportes).

Produce PDFs realistas + un ground_truth.json con los valores verdaderos. Sirve
para dos cosas a la vez:
  1. Datos de demo para correr el pipeline end-to-end sin documentos reales.
  2. Datos ETIQUETADOS para entrenar el clasificador y destilar el extractor
     (el maestro LLM etiqueta; aquí ya tienes el ground truth para evaluar).

Uso:
    python -m data.synthetic.generate --out samples --invoices 8 --contracts 4 --reports 3
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

VENDORS = [
    ("Comercializadora Andina S.A.C.", "20123456789"),
    ("Servicios Globales del Pacífico E.I.R.L.", "20987654321"),
    ("Distribuidora Los Incas S.A.", "20456789123"),
    ("TecnoSoluciones Perú S.A.C.", "20741852963"),
    ("Importaciones del Sur S.R.L.", "20369258147"),
]
CUSTOMERS = [
    "Tiendas del Sur E.I.R.L.", "Corporación Lima Norte S.A.",
    "Inversiones Miraflores S.A.C.", "Grupo Empresarial Arequipa S.A.",
]
ITEMS = [
    "Servicio de consultoría", "Licencia de software anual", "Soporte técnico mensual",
    "Equipo de cómputo", "Materiales de oficina", "Servicio de mantenimiento",
    "Capacitación corporativa", "Hosting y nube", "Mobiliario", "Servicio de auditoría",
]
DEPARTMENTS = ["Finanzas", "Operaciones", "Comercial", "Tecnología", "Recursos Humanos"]
LAWS = ["Ley peruana", "Legislación de la República del Perú", "Código Civil del Perú"]


def _rand_date(start_year: int = 2024) -> date:
    start = date(start_year, 1, 1)
    return start + timedelta(days=random.randint(0, 600))


def _draw_lines(path: Path, lines: list[str]) -> None:
    c = canvas.Canvas(str(path), pagesize=A4)
    width, height = A4
    c.setFont("Courier", 10)
    y = height - 60
    for line in lines:
        c.drawString(50, y, line)
        y -= 16
        if y < 60:
            c.showPage()
            c.setFont("Courier", 10)
            y = height - 60
    c.save()


# --------------------------------------------------------------------------- #
def make_invoice(idx: int, inconsistent: bool = False) -> tuple[list[str], dict]:
    vendor, ruc = random.choice(VENDORS)
    customer = random.choice(CUSTOMERS)
    issue = _rand_date()
    due = issue + timedelta(days=random.choice([15, 30, 45]))
    n_items = random.randint(1, 4)
    items = []
    detail_lines = ["Detalle:"]
    for i in range(1, n_items + 1):
        desc = random.choice(ITEMS)
        qty = random.randint(1, 10)
        unit = round(random.uniform(50, 2000), 2)
        amount = round(qty * unit, 2)
        items.append({"description": desc, "quantity": qty, "unit_price": unit, "amount": amount})
        detail_lines.append(f"{i} | {desc} | {qty} | {unit:.2f} | {amount:.2f}")

    subtotal = round(sum(it["amount"] for it in items), 2)
    tax = round(subtotal * 0.18, 2)
    total = round(subtotal + tax, 2)
    if inconsistent:
        # Total deliberadamente mal sumado: el documento es internamente
        # inconsistente. La extracción lo capturará bien (coincide con el doc),
        # pero el guardarraíl de validación lo detectará -> revisión humana.
        total = round(total + random.uniform(150, 900), 2)
    number = f"F{random.randint(1,9):03d}-{random.randint(1,99999):08d}"

    lines = [
        "FACTURA ELECTRONICA",
        "",
        f"N° Factura: {number}",
        f"Fecha de emisión: {issue.isoformat()}",
        f"Vencimiento: {due.isoformat()}",
        f"Emisor: {vendor}",
        f"RUC: {ruc}",
        f"Cliente: {customer}",
        "Moneda: PEN",
        "",
        *detail_lines,
        "",
        f"Subtotal: {subtotal:.2f}",
        f"IGV (18%): {tax:.2f}",
        f"Total a pagar: {total:.2f}",
    ]
    gt = {
        "document_type": "invoice",
        "inconsistent": inconsistent,
        "fields": {
            "invoice_number": number,
            "issue_date": issue.isoformat(),
            "due_date": due.isoformat(),
            "vendor_name": vendor,
            "vendor_tax_id": ruc,
            "customer_name": customer,
            "currency": "PEN",
            "subtotal": subtotal,
            "tax": tax,
            "total": total,
            "line_items": items,
        },
    }
    return lines, gt


def make_contract(idx: int) -> tuple[list[str], dict]:
    provider, _ = random.choice(VENDORS)
    client = random.choice(CUSTOMERS)
    eff = _rand_date()
    exp = eff + timedelta(days=random.choice([365, 730, 1095]))
    value = round(random.uniform(10000, 500000), 2)
    cid = f"CTR-{random.randint(2024,2026)}-{random.randint(100,999)}"
    law = random.choice(LAWS)
    termination = "Cualquiera de las partes puede resolver con 30 días de aviso previo."

    lines = [
        "CONTRATO DE PRESTACION DE SERVICIOS",
        "",
        f"N° Contrato: {cid}",
        f"Título: Contrato de prestación de servicios profesionales",
        f"Proveedor: {provider}",
        f"Cliente: {client}",
        f"Vigencia desde: {eff.isoformat()}",
        f"Vigencia hasta: {exp.isoformat()}",
        f"Valor del contrato: {value:.2f}",
        "Moneda: PEN",
        f"Ley aplicable: {law}",
        f"Cláusula de rescisión: {termination}",
        "",
        "Las partes celebran el presente contrato de buena fe.",
    ]
    gt = {
        "document_type": "contract",
        "fields": {
            "contract_id": cid,
            "title": "Contrato de prestación de servicios profesionales",
            "parties": [
                {"name": provider, "role": "Proveedor"},
                {"name": client, "role": "Cliente"},
            ],
            "effective_date": eff.isoformat(),
            "expiration_date": exp.isoformat(),
            "contract_value": value,
            "currency": "PEN",
            "governing_law": law,
            "termination_clause": termination,
        },
    }
    return lines, gt


def make_report(idx: int) -> tuple[list[str], dict]:
    dept = random.choice(DEPARTMENTS)
    p_start = _rand_date()
    p_end = p_start + timedelta(days=90)
    rid = f"RPT-{random.randint(1000,9999)}"
    metrics = [
        {"name": "Ingresos", "value": round(random.uniform(50000, 500000), 2), "unit": "PEN"},
        {"name": "Churn", "value": round(random.uniform(1, 10), 1), "unit": "%"},
        {"name": "NPS", "value": random.randint(10, 80), "unit": "pts"},
    ]
    title = f"Reporte ejecutivo {dept} Q{random.randint(1,4)}"
    summary = f"Resumen del desempeño del área de {dept} en el periodo."

    metric_lines = [f"- {m['name']}: {m['value']} {m['unit']}" for m in metrics]
    lines = [
        "REPORTE EJECUTIVO",
        "",
        f"ID Reporte: {rid}",
        f"Título: {title}",
        f"Autor: Equipo de {dept}",
        f"Periodo desde: {p_start.isoformat()}",
        f"Periodo hasta: {p_end.isoformat()}",
        f"Área: {dept}",
        f"Resumen ejecutivo: {summary}",
        "",
        "Métricas clave:",
        *metric_lines,
    ]
    gt = {
        "document_type": "report",
        "fields": {
            "report_id": rid,
            "title": title,
            "author": f"Equipo de {dept}",
            "period_start": p_start.isoformat(),
            "period_end": p_end.isoformat(),
            "department": dept,
            "summary": summary,
            "metrics": metrics,
        },
    }
    return lines, gt


def generate(out_dir: str, invoices: int, contracts: int, reports: int, seed: int = 42, bad_invoices: int = 2) -> dict:
    random.seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ground_truth: dict[str, dict] = {}

    plan = (
        [("invoice", lambda i: make_invoice(i, inconsistent=False))] * invoices
        + [("invoice", lambda i: make_invoice(i, inconsistent=True))] * bad_invoices
        + [("contract", make_contract)] * contracts
        + [("report", make_report)] * reports
    )
    counters = {"invoice": 0, "contract": 0, "report": 0}
    for dtype, maker in plan:
        counters[dtype] += 1
        lines, gt = maker(counters[dtype])
        fname = f"{dtype}_{counters[dtype]:03d}.pdf"
        _draw_lines(out / fname, lines)
        ground_truth[fname] = gt

    (out / "ground_truth.json").write_text(
        json.dumps(ground_truth, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    n_bad = sum(1 for g in ground_truth.values() if g.get("inconsistent"))
    print(f"Generados {len(plan)} documentos en {out}/ (+ ground_truth.json) — {n_bad} facturas inconsistentes (para revisión)")
    return ground_truth


def main() -> None:
    ap = argparse.ArgumentParser(description="Generador de documentos sintéticos")
    ap.add_argument("--out", default="samples")
    ap.add_argument("--invoices", type=int, default=8)
    ap.add_argument("--contracts", type=int, default=4)
    ap.add_argument("--reports", type=int, default=3)
    ap.add_argument("--bad-invoices", type=int, default=2, dest="bad_invoices")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generate(args.out, args.invoices, args.contracts, args.reports, args.seed, args.bad_invoices)


if __name__ == "__main__":
    main()
