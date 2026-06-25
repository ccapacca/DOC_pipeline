"""Fine-tuning del alumno por destilación con QLoRA (camino B, parte 2/2).

Entrena un modelo pequeño (Qwen2.5-3B por defecto — Apache-2.0 y fuerte en
español) con LoRA 4-bit (QLoRA) sobre las etiquetas del maestro, para que emita
JSON estructurado válido. El resultado corre barato/rápido (idealmente con vLLM
+ `guided_json` para forzar JSON 100% válido en inferencia).

Requiere `transformers`, `peft`, `trl`, `bitsandbytes`, `datasets`, GPU con CUDA.
No corre en un sandbox sin GPU/HF; el código es el que ejecutarías en tu entorno.

Uso:
    python -m training.distillation.train \
        --data data/distillation/train.jsonl \
        --base Qwen/Qwen2.5-3B-Instruct --epochs 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "distillation" / "train.jsonl"))
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "distilled-extractor"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    ds = load_dataset("json", data_files=args.data, split="train")

    def format_chat(example):
        return {"text": tok.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)}

    ds = ds.map(format_chat)

    sft_config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        max_seq_length=2048,
        packing=False,
        dataset_text_field="text",
        report_to=[],
    )

    trainer = SFTTrainer(model=model, args=sft_config, train_dataset=ds, peft_config=peft_config)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(
        f"Adaptadores LoRA guardados en {args.out}.\n"
        f"Úsalo con DISTILLED_MODEL_PATH={args.out} (idealmente sirviendo con vLLM "
        f"y guided_json para JSON garantizado)."
    )


if __name__ == "__main__":
    main()
