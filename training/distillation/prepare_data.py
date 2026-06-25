"""Preparación de datos para destilación (camino B, parte 1/2).

El MAESTRO (Claude vía Bedrock/Anthropic) etiqueta documentos produciendo el JSON
estructurado "de oro". Esas etiquetas se vuelven los ejemplos de entrenamiento del
ALUMNO (un modelo pequeño que luego corre barato y rápido).

Genera un JSONL con formato de chat (system/user/assistant) listo para SFT.

Requiere un extractor LLM configurado (ANTHROPIC_API_KEY o Bedrock). Para grandes
volúmenes conviene usar Amazon Bedrock Batch Inference.

Uso:
    python -m training.distillation.prepare_data --samples samples --out data/distillation/train.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=str(ROOT / "samples"))
    ap.add_argument("--out", default=str(ROOT / "data" / "distillation" / "train.jsonl"))
    args = ap.parse_args()

    import sys

    sys.path.insert(0, str(ROOT))
    from schemas import DocumentType, schema_for
    from src.config import SETTINGS
    from src.extraction import EXTRACTION_SYSTEM, _build_prompt, get_extractor
    from src.ocr import LocalOCR

    extractor = get_extractor(SETTINGS)
    if extractor.name == "heuristic":
        raise SystemExit(
            "No hay extractor LLM (maestro) configurado. Define ANTHROPIC_API_KEY o "
            "BEDROCK_MODEL_ID + AWS_REGION para que el maestro genere etiquetas."
        )

    samples = Path(args.samples)
    gt = json.loads((samples / "ground_truth.json").read_text(encoding="utf-8"))
    ocr = LocalOCR()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for fname, meta in gt.items():
            pdf = samples / fname
            if not pdf.exists():
                continue
            text = ocr.extract_text(pdf).text
            dtype = DocumentType(meta["document_type"])
            # El maestro produce el objeto estructurado
            doc = extractor.extract(text, dtype, str(pdf))
            target = json.dumps(doc.model_dump(mode="json", exclude={"meta"}), ensure_ascii=False)
            schema = json.dumps(schema_for(dtype).model_json_schema(), ensure_ascii=False)
            record = {
                "messages": [
                    {"role": "system", "content": EXTRACTION_SYSTEM + f"\nEsquema:\n{schema}"},
                    {"role": "user", "content": _build_prompt(text, dtype)},
                    {"role": "assistant", "content": target},
                ]
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    print(f"Escritos {n} ejemplos etiquetados por el maestro en {out_path}")


if __name__ == "__main__":
    main()
