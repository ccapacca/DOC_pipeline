"""Demo end-to-end del pipeline (modo offline por defecto).

Ejecuta el flujo completo sobre los PDFs de `samples/`:
  generar (si falta) -> procesar -> reconciliar -> evaluar -> Q&A de ejemplo.

    python -m scripts.run_demo
    python -m scripts.run_demo --regenerate --invoices 10 --contracts 5 --reports 4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.synthetic.generate import generate
from eval.scorecard import evaluate_results
from src.config import SETTINGS
from src.pipeline import DocumentPipeline

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def ensure_data(regenerate: bool, inv: int, con: int, rep: int) -> dict:
    gt_path = SAMPLES / "ground_truth.json"
    if regenerate or not gt_path.exists():
        return generate(str(SAMPLES), inv, con, rep)
    return json.loads(gt_path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--reset", action="store_true",
                    help="Trunca el warehouse antes de procesar (demo reproducible)")
    ap.add_argument("--invoices", type=int, default=8)
    ap.add_argument("--contracts", type=int, default=4)
    ap.add_argument("--reports", type=int, default=3)
    args = ap.parse_args()

    if args.reset:
        from src.warehouse import get_warehouse
        get_warehouse(SETTINGS).reset_schema()
        print("[demo] Warehouse reiniciado.\n")

    ground_truth = ensure_data(args.regenerate, args.invoices, args.contracts, args.reports)

    print("\n### MODO DE EJECUCIÓN (proveedores seleccionados) ###")
    for layer, impl in SETTINGS.describe_mode().items():
        print(f"  {layer:<16}: {impl}")

    pdfs = sorted(str(p) for p in SAMPLES.glob("*.pdf"))

    pipeline = DocumentPipeline(SETTINGS)
    summary = pipeline.run(pdfs)

    print("\n### RESULTADOS POR DOCUMENTO ###")
    for r in summary.results:
        name = Path(r.source_uri).name
        if r.error:
            print(f"  {name:<20} ERROR: {r.error}")
            continue
        conf = r.validation.confidence if r.validation else 0
        n_iss = len(r.validation.issues) if r.validation else 0
        print(
            f"  {name:<20} tipo={r.document_type.value:<9} ruta={r.route:<7}"
            f" conf={conf:<5} issues={n_iss} intentos={r.attempts}"
            f" pii={sum((r.pii.findings or {}).values()) if r.pii else 0}"
        )

    # Documentos enviados a revisión humana (y por qué)
    review = [r for r in summary.results if r.route == "review" and r.validation]
    if review:
        print("\n### COLA DE REVISIÓN HUMANA (motivos) ###")
        for r in review:
            reasons = "; ".join(i.message for i in r.validation.issues) or "baja confianza"
            print(f"  {Path(r.source_uri).name}: {reasons}")

    print("\n### RECONCILIACIÓN / INTEGRIDAD ###")
    rec = summary.reconciliation
    print(f"  Procesados={rec.processed} Cargados={rec.loaded} Revisión={rec.review}")
    for note in rec.notes:
        print(f"  - {note}")
    # Integridad de extracción: ¿los totales cargados coinciden con el ground truth
    # de ESAS mismas facturas? (las inconsistentes fueron a revisión, no se cargan)
    loaded_invoices = {
        Path(r.source_uri).name
        for r in summary.results
        if r.route == "load" and r.document_type and r.document_type.value == "invoice"
    }
    gt_loaded_total = round(
        sum(gt["fields"]["total"] for f, gt in ground_truth.items() if f in loaded_invoices), 2
    )
    actual = rec.actual_invoice_total
    scale = max(abs(gt_loaded_total), 1.0)
    integ_ok = abs(gt_loaded_total - actual) <= 0.02 * scale
    print(
        f"  Integridad facturas cargadas: ground_truth={gt_loaded_total} "
        f"warehouse={actual} -> {'OK' if integ_ok else 'DESCUADRE'}"
    )

    print("\n### SCORECARD ###")
    card = evaluate_results(summary.results, ground_truth)
    print(card.render())

    print("\n### Q&A AGÉNTICO (ejemplos) ###")
    agent = pipeline.make_agent()
    for q in [
        "¿Cuánto se facturó en total?",
        "¿Cuántas facturas hay con total mayor a 5000?",
        "¿Qué dice la cláusula de rescisión de los contratos?",
    ]:
        ans = agent.ask(q)
        print(f"\n  P: {q}")
        print(f"  Ruta: {ans.route}")
        print(f"  R: {ans.answer}")

    out_card = SETTINGS.sqlite_path.replace("warehouse.db", "scorecard.json")
    card.to_json(out_card)
    print(f"\nScorecard guardado en {out_card}")


if __name__ == "__main__":
    main()
