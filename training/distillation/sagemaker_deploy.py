"""Despliega el modelo destilado como endpoint en Amazon SageMaker.

Usa el contenedor oficial Hugging Face TGI (Text Generation Inference),
que sirve modelos causales con un protocolo HTTP optimizado (batching
continuo, paged attention, streaming, y guided JSON con grammar).

Dos modos:
  A) Desplegar desde un Training Job previo (--model-data s3://...).
  B) Desplegar un modelo del Hub de Hugging Face directamente (--hf-model).

Uso (A — modelo destilado entrenado en SageMaker):
    python -m training.distillation.sagemaker_deploy \\
        --model-data s3://mi-bucket/.../model.tar.gz \\
        --endpoint-name doc-intel-distilled \\
        --instance ml.g5.2xlarge

Uso (B — modelo del Hub para validar el camino end-to-end sin entrenar):
    python -m training.distillation.sagemaker_deploy \\
        --hf-model Qwen/Qwen2.5-3B-Instruct \\
        --endpoint-name doc-intel-distilled \\
        --instance ml.g5.2xlarge

Después de desplegar, define en .env:
    SAGEMAKER_ENDPOINT_NAME=doc-intel-distilled
    SAGEMAKER_REGION=us-east-1
y el pipeline usará automáticamente este endpoint.
"""
from __future__ import annotations

import argparse
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--model-data", help="S3 URI del modelo entrenado (model.tar.gz)")
    group.add_argument("--hf-model", help="ID del modelo en Hugging Face Hub (ej. Qwen/Qwen2.5-3B-Instruct)")
    ap.add_argument("--endpoint-name", default="doc-intel-distilled")
    ap.add_argument("--instance", default="ml.g5.2xlarge")
    ap.add_argument("--initial-instance-count", type=int, default=1)
    args = ap.parse_args()

    import sagemaker
    from sagemaker.huggingface import HuggingFaceModel, get_huggingface_llm_image_uri

    role = os.environ.get("SAGEMAKER_ROLE_ARN")
    region = os.environ.get("AWS_REGION") or os.environ.get("SAGEMAKER_REGION")
    if not role or not region:
        raise SystemExit("Faltan SAGEMAKER_ROLE_ARN o AWS_REGION.")

    session = sagemaker.Session()

    # Imagen oficial TGI (Text Generation Inference) para LLMs
    image_uri = get_huggingface_llm_image_uri("huggingface", version="2.3.1")

    env = {
        "MAX_INPUT_LENGTH": "4096",
        "MAX_TOTAL_TOKENS": "6144",
        "MAX_BATCH_PREFILL_TOKENS": "8192",
        "MESSAGES_API_ENABLED": "true",
    }
    if args.hf_model:
        env["HF_MODEL_ID"] = args.hf_model

    model = HuggingFaceModel(
        image_uri=image_uri,
        model_data=args.model_data,  # None si se usa --hf-model (HF_MODEL_ID lo cubre)
        role=role,
        env=env,
        sagemaker_session=session,
    )

    predictor = model.deploy(
        initial_instance_count=args.initial_instance_count,
        instance_type=args.instance,
        endpoint_name=args.endpoint_name,
        container_startup_health_check_timeout=900,
    )
    print(f"[sagemaker] Endpoint desplegado: {predictor.endpoint_name}")
    print(
        "Smoke test:\n"
        "  aws sagemaker-runtime invoke-endpoint \\\n"
        f"    --endpoint-name {predictor.endpoint_name} \\\n"
        "    --content-type application/json \\\n"
        '    --body \'{"inputs":"Hola","parameters":{"max_new_tokens":16}}\' out.json'
    )


if __name__ == "__main__":
    main()
