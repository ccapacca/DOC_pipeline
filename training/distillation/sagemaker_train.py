"""Lanza el entrenamiento de destilación QLoRA en Amazon SageMaker
Training Jobs.

Por qué SageMaker en vez de correr el script local:
  - GPUs gestionadas (g5.xlarge, g5.2xlarge, etc.) bajo demanda.
  - Spot instances para abaratar ~70% el costo.
  - Métricas, logs y checkpoints en S3 automáticamente.
  - El modelo entrenado queda registrado en SageMaker Model Registry
    y listo para desplegar como endpoint.

Este script:
  1. Sube el JSONL de entrenamiento (generado por prepare_data.py) a S3.
  2. Configura un HuggingFace Estimator con el toolkit de SageMaker.
  3. Lanza el Training Job apuntando al script training/distillation/train.py
     (el mismo que ya tenemos para correr local).

Uso:
    export AWS_REGION=us-east-1
    export SAGEMAKER_ROLE_ARN=arn:aws:iam::123456789012:role/SageMakerExecutionRole
    export SAGEMAKER_BUCKET=mi-bucket-sagemaker
    python -m training.distillation.sagemaker_train \\
        --data data/distillation/train.jsonl \\
        --base Qwen/Qwen2.5-3B-Instruct \\
        --instance ml.g5.2xlarge

Requiere `sagemaker>=2.230`, credenciales AWS y un rol IAM con permisos
de SageMaker + acceso al bucket S3.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "distillation" / "train.jsonl"))
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--instance", default="ml.g5.2xlarge")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--job-name", default=None)
    ap.add_argument("--use-spot", action="store_true",
                    help="Usar spot instances (~70%% más barato; puede ser interrumpido)")
    args = ap.parse_args()

    import sagemaker
    from sagemaker.huggingface import HuggingFace
    from sagemaker.inputs import TrainingInput

    role = os.environ.get("SAGEMAKER_ROLE_ARN")
    bucket = os.environ.get("SAGEMAKER_BUCKET")
    region = os.environ.get("AWS_REGION") or os.environ.get("SAGEMAKER_REGION")
    if not role or not bucket or not region:
        raise SystemExit(
            "Faltan variables de entorno: SAGEMAKER_ROLE_ARN, SAGEMAKER_BUCKET, "
            "AWS_REGION (o SAGEMAKER_REGION)."
        )

    session = sagemaker.Session(default_bucket=bucket)

    # 1. Subir el JSONL de entrenamiento a S3
    s3_input = session.upload_data(
        path=args.data,
        bucket=bucket,
        key_prefix="doc-intel/distillation/input",
    )
    print(f"[sagemaker] Datos subidos a {s3_input}")

    # 2. Configurar el HuggingFace Estimator
    hyperparameters = {
        "data": "/opt/ml/input/data/train/train.jsonl",
        "base": args.base,
        "epochs": args.epochs,
        "out": "/opt/ml/model",
    }

    # El source_dir incluye train.py + un requirements.txt para las deps
    # de entrenamiento (peft, trl, bitsandbytes, accelerate, etc.)
    estimator = HuggingFace(
        entry_point="train.py",
        source_dir=str(ROOT / "training" / "distillation"),
        role=role,
        instance_type=args.instance,
        instance_count=1,
        transformers_version="4.46",
        pytorch_version="2.3",
        py_version="py311",
        hyperparameters=hyperparameters,
        use_spot_instances=args.use_spot,
        max_run=24 * 3600,        # 24h tope
        max_wait=24 * 3600 if args.use_spot else None,
        base_job_name="doc-intel-distill",
        sagemaker_session=session,
    )

    # 3. Lanzar el Training Job
    estimator.fit(
        inputs={"train": TrainingInput(s3_data=s3_input, content_type="application/jsonl")},
        job_name=args.job_name,
    )
    print(f"[sagemaker] Training job terminado.")
    print(f"[sagemaker] Artefacto del modelo: {estimator.model_data}")
    print(
        "\nSiguiente paso: desplegar el modelo como endpoint:\n"
        f"  python -m training.distillation.sagemaker_deploy --model-data {estimator.model_data}"
    )


if __name__ == "__main__":
    main()
