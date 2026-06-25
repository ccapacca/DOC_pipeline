"""Entrenamiento del clasificador de documentos (camino A).

Fine-tunea un modelo multilingüe (xlm-roberta-base por defecto) para clasificar
facturas / contratos / reportes. Usa el texto OCR de los PDFs sintéticos +
ground_truth.json como etiquetas.

En producción:
  * Para layouts ricos, cambia a LayoutLMv3 (usa texto + posición + imagen).
  * Para más volumen/variedad, mezcla con RVL-CDIP (16 clases de documentos).

Requiere `transformers`, `datasets`, `torch` (descarga pesos de HF). Corre en tu
entorno con GPU; no en un sandbox sin acceso a Hugging Face.

Uso:
    python -m training.classifier.train --epochs 3 --model xlm-roberta-base
    python -m training.classifier.train --smoke      # prueba rápida en CPU
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLES = ROOT / "samples"
LABELS = ["invoice", "contract", "report"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}


def load_dataset(samples_dir: Path):
    """Construye (texto, etiqueta) desde los PDFs y el ground_truth."""
    import sys

    sys.path.insert(0, str(ROOT))
    from src.ocr import LocalOCR

    gt = json.loads((samples_dir / "ground_truth.json").read_text(encoding="utf-8"))
    ocr = LocalOCR()
    texts, labels = [], []
    for fname, meta in gt.items():
        pdf = samples_dir / fname
        if not pdf.exists():
            continue
        texts.append(ocr.extract_text(pdf).text)
        labels.append(LABEL2ID[meta["document_type"]])
    return texts, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "classifier"))
    ap.add_argument("--samples", default=str(SAMPLES))
    ap.add_argument("--smoke", action="store_true", help="modelo diminuto + 1 paso (sanity check)")
    args = ap.parse_args()

    import numpy as np
    from datasets import Dataset
    from sklearn.model_selection import train_test_split
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    model_name = "hf-internal-testing/tiny-random-RobertaForSequenceClassification" if args.smoke else args.model

    texts, labels = load_dataset(Path(args.samples))
    if len(set(labels)) < 2:
        raise SystemExit("Se necesitan al menos 2 clases. Genera más datos con data.synthetic.generate.")

    x_tr, x_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.25, random_state=42, stratify=labels)

    tok = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tok(batch["text"], truncation=True, padding="max_length", max_length=256)

    ds_tr = Dataset.from_dict({"text": x_tr, "label": y_tr}).map(tokenize, batched=True)
    ds_te = Dataset.from_dict({"text": x_te, "label": y_te}).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )

    def metrics(eval_pred):
        logits, y = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": float((preds == y).mean())}

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=1 if args.smoke else args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        max_steps=1 if args.smoke else -1,
        report_to=[],
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds_tr, eval_dataset=ds_te, compute_metrics=metrics)
    trainer.train()
    print(trainer.evaluate())
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"Modelo guardado en {args.out}. Úsalo con CLASSIFIER_MODEL_PATH={args.out}")


if __name__ == "__main__":
    main()
