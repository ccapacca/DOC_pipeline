"""Fine-tuning de embeddings + reranker para RAG (camino C).

Dos etapas, como en producción:
  1. Bi-encoder (recuperador): sentence-transformers con MultipleNegativesRanking
     Loss sobre pares (consulta, pasaje_relevante). Los negativos se toman del
     propio batch (in-batch negatives); para mejores resultados, añade negativos
     duros generados por LLM.
  2. Cross-encoder (reranker): reordena los candidatos del bi-encoder. Un reranker
     afinado en TU dominio supera a uno genérico.

Las consultas de entrenamiento se sintetizan a partir de los campos extraídos
(p. ej. "factura de {vendor} por {total}") emparejadas con el texto del documento.

Requiere `sentence-transformers`, `torch` (descarga pesos de HF), idealmente GPU.
No corre en un sandbox sin acceso a Hugging Face.

Uso:
    python -m training.embeddings.train --base Alibaba-NLP/gte-multilingual-base --epochs 2
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def build_pairs(samples_dir: Path) -> list[tuple[str, str]]:
    """(consulta sintética, pasaje del documento) a partir del ground_truth."""
    import sys

    sys.path.insert(0, str(ROOT))
    from src.ocr import LocalOCR

    gt = json.loads((samples_dir / "ground_truth.json").read_text(encoding="utf-8"))
    ocr = LocalOCR()
    pairs: list[tuple[str, str]] = []
    for fname, meta in gt.items():
        pdf = samples_dir / fname
        if not pdf.exists():
            continue
        text = ocr.extract_text(pdf).text
        f = meta["fields"]
        dt = meta["document_type"]
        queries: list[str] = []
        if dt == "invoice":
            queries = [
                f"factura de {f.get('vendor_name')}",
                f"factura por {f.get('total')} {f.get('currency')}",
                f"comprobante {f.get('invoice_number')}",
            ]
        elif dt == "contract":
            queries = [
                f"contrato con {f.get('parties', [{}])[0].get('name','')}",
                f"contrato {f.get('contract_id')}",
                "cláusula de rescisión del contrato",
            ]
        elif dt == "report":
            queries = [f"reporte de {f.get('department')}", f.get("title", "reporte")]
        for q in queries:
            if q and q.strip():
                pairs.append((q, text))
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Alibaba-NLP/gte-multilingual-base")
    ap.add_argument("--reranker-base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "embeddings"))
    ap.add_argument("--samples", default=str(ROOT / "samples"))
    ap.add_argument("--train-reranker", action="store_true")
    args = ap.parse_args()

    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    pairs = build_pairs(Path(args.samples))
    if not pairs:
        raise SystemExit("No se generaron pares. Genera datos con data.synthetic.generate.")
    random.shuffle(pairs)

    # --- Etapa 1: bi-encoder con MultipleNegativesRankingLoss ---
    model = SentenceTransformer(args.base, trust_remote_code=True)
    train_examples = [InputExample(texts=[q, p]) for q, p in pairs]
    loader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    loss = losses.MultipleNegativesRankingLoss(model)
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=args.epochs,
        warmup_steps=int(0.1 * len(loader)),
        show_progress_bar=True,
    )
    bi_out = Path(args.out) / "bi-encoder"
    model.save(str(bi_out))
    print(f"Bi-encoder guardado en {bi_out}. Úsalo con EMBEDDING_MODEL_NAME={bi_out}")

    # --- Etapa 2 (opcional): cross-encoder reranker ---
    if args.train_reranker:
        from sentence_transformers import CrossEncoder
        from sentence_transformers.cross_encoder.evaluation import CEBinaryClassificationEvaluator  # noqa: F401

        ce = CrossEncoder(args.reranker_base, num_labels=1)
        # positivos (label 1) + negativos aleatorios (label 0)
        texts = [p for _, p in pairs]
        ce_samples = []
        for q, p in pairs:
            ce_samples.append(InputExample(texts=[q, p], label=1.0))
            neg = random.choice(texts)
            if neg != p:
                ce_samples.append(InputExample(texts=[q, neg], label=0.0))
        ce_loader = DataLoader(ce_samples, shuffle=True, batch_size=args.batch_size)
        ce.fit(train_dataloader=ce_loader, epochs=args.epochs, warmup_steps=50)
        ce_out = Path(args.out) / "reranker"
        ce.save(str(ce_out))
        print(f"Reranker guardado en {ce_out}. Úsalo con RERANKER_MODEL_NAME={ce_out}")


if __name__ == "__main__":
    main()
