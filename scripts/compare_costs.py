"""Compara costo y latencia de dos rutas de extracción sobre el mismo
corpus: el LLM online (Groq por defecto) versus el modelo destilado
servido en SageMaker. Este es el argumento numérico para defender la
destilación en una entrevista o en un informe de ingeniería.

Mide para cada ruta:
  - Latencia p50 / p95 por documento (segundos)
  - Tiempo total de procesamiento del corpus
  - Costo estimado por 1000 documentos (configurable por CLI)
  - Validez de esquema (% de extracciones que parsean al schema)

Uso:
    # 1. Asegúrate de tener Groq configurado (.env con GROQ_API_KEY)
    # 2. Asegúrate de haber desplegado el endpoint de SageMaker
    export SAGEMAKER_ENDPOINT_NAME=doc-intel-distilled
    export SAGEMAKER_REGION=us-east-1

    python -m scripts.compare_costs --groq-per-1m-tokens 0.59 --sm-hourly 1.515

Por qué los defaults:
  - Groq llama-3.3-70b: ~$0.59 / 1M tokens (precio público a fecha de redacción).
  - SageMaker ml.g5.2xlarge: ~$1.515 / hora.
Actualiza con los precios reales al momento de medir.
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


def run_route(name: str, settings, pdfs: list[str]) -> dict:
    """Procesa los PDFs y devuelve métricas para una ruta dada."""
    # Import perezoso para que cada ruta cree su pipeline con SUS settings
    from src.pipeline import DocumentPipeline

    pipeline = DocumentPipeline(settings)
    latencies = []
    schema_valid = 0
    for p in pdfs:
        t0 = time.perf_counter()
        r = pipeline.process_document(p)
        latencies.append(time.perf_counter() - t0)
        if r.document is not None and r.error is None:
            schema_valid += 1
    return {
        "route": name,
        "extractor": pipeline.extractor.name,
        "n_docs": len(pdfs),
        "total_seconds": round(sum(latencies), 2),
        "p50_seconds": round(statistics.median(latencies), 2) if latencies else 0,
        "p95_seconds": round(sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)], 2) if latencies else 0,
        "schema_valid": schema_valid,
        "schema_validity_rate": round(schema_valid / len(latencies), 3) if latencies else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groq-per-1m-tokens", type=float, default=0.59,
                    help="Precio Groq en USD por 1M tokens (entrada+salida promedio)")
    ap.add_argument("--avg-tokens-per-doc", type=int, default=2500,
                    help="Tokens promedio (entrada+salida) por documento procesado")
    ap.add_argument("--sm-hourly", type=float, default=1.515,
                    help="Costo por hora del endpoint SageMaker en USD")
    args = ap.parse_args()

    from src.config import Settings

    pdfs = sorted(str(p) for p in SAMPLES.glob("*.pdf"))
    if not pdfs:
        raise SystemExit("No hay PDFs en samples/. Corre data.synthetic.generate primero.")

    # Ruta A: Groq (deshabilitando SageMaker)
    groq_settings = Settings(sagemaker_endpoint_name=None)
    groq_metrics = run_route("Groq online", groq_settings, pdfs)

    # Ruta B: SageMaker (asume SAGEMAKER_ENDPOINT_NAME definido)
    sm_settings = Settings(groq_api_key=None)  # forzamos a no usar Groq
    if not sm_settings.use_sagemaker():
        raise SystemExit(
            "SageMaker no está configurado: define SAGEMAKER_ENDPOINT_NAME y "
            "SAGEMAKER_REGION (o AWS_REGION) antes de correr la comparación."
        )
    sm_metrics = run_route("SageMaker destilado", sm_settings, pdfs)

    # Costos por 1000 docs
    groq_cost_per_1k = round(args.groq_per_1m_tokens * args.avg_tokens_per_doc / 1000, 4)
    # SageMaker = $/h * (segundos / 3600) extrapolado a 1000 docs
    sec_per_doc = sm_metrics["total_seconds"] / max(sm_metrics["n_docs"], 1)
    sm_cost_per_1k = round(args.sm_hourly * sec_per_doc * 1000 / 3600, 4)

    print("\n================ COMPARATIVO COSTO/LATENCIA ================")
    for m in (groq_metrics, sm_metrics):
        print(f"\n[{m['route']}] ({m['extractor']})")
        print(f"  n_docs              : {m['n_docs']}")
        print(f"  tiempo total (s)    : {m['total_seconds']}")
        print(f"  latencia p50/p95 (s): {m['p50_seconds']} / {m['p95_seconds']}")
        print(f"  validez de esquema  : {m['schema_validity_rate']:.1%}")
    print("\nCosto estimado por 1000 documentos (USD):")
    print(f"  Groq online         : ${groq_cost_per_1k}")
    print(f"  SageMaker destilado : ${sm_cost_per_1k}")
    diff = groq_cost_per_1k - sm_cost_per_1k
    pct = (diff / groq_cost_per_1k * 100) if groq_cost_per_1k else 0
    verb = "ahorro" if diff > 0 else "sobrecosto"
    print(f"  {verb}              : ${abs(round(diff, 4))} ({pct:.1f}%)")
    print("============================================================\n")


if __name__ == "__main__":
    main()
