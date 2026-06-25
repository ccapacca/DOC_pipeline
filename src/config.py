"""Configuración central del pipeline.

El pipeline funciona en dos modos, seleccionados automáticamente según las
variables de entorno disponibles:

  * MODO OFFLINE (por defecto): no requiere AWS ni GPU. OCR con pdfplumber,
    extracción heurística, embeddings TF-IDF, warehouse en SQLite. Pensado para
    correr la demo end-to-end en cualquier máquina.

  * MODO PRODUCCIÓN: usa AWS (S3, Textract, Bedrock, Redshift), la API de
    Anthropic y/o sentence-transformers. Se activa cuando defines las variables
    correspondientes (ver .env.example).

No hay credenciales hardcodeadas en ningún archivo; todo viene de entorno.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # python-dotenv es opcional
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = PROJECT_ROOT / "samples"


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # --- Selección de proveedor (None => usar fallback offline) ---
    aws_region: str | None = os.environ.get("AWS_REGION")
    s3_bucket: str | None = os.environ.get("S3_BUCKET")
    bedrock_model_id: str | None = os.environ.get("BEDROCK_MODEL_ID")  # ej. anthropic.claude-3-5-sonnet-...
    anthropic_api_key: str | None = os.environ.get("ANTHROPIC_API_KEY")
    anthropic_model: str = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    groq_api_key: str | None = os.environ.get("GROQ_API_KEY")
    groq_model: str = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    sagemaker_endpoint_name: str | None = os.environ.get("SAGEMAKER_ENDPOINT_NAME")
    sagemaker_region: str | None = os.environ.get("SAGEMAKER_REGION") or os.environ.get("AWS_REGION")
    distilled_model_path: str | None = os.environ.get("DISTILLED_MODEL_PATH")
    classifier_model_path: str | None = os.environ.get("CLASSIFIER_MODEL_PATH")
    embedding_model_name: str | None = os.environ.get("EMBEDDING_MODEL_NAME")  # ej. gte-multilingual-base
    reranker_model_name: str | None = os.environ.get("RERANKER_MODEL_NAME")

    # --- Warehouse ---
    warehouse_dsn: str | None = os.environ.get("WAREHOUSE_DSN")  # postgres/redshift DSN; None => SQLite
    sqlite_path: str = os.environ.get("SQLITE_PATH", str(OUTPUTS_DIR / "warehouse.db"))

    # --- Comportamiento ---
    confidence_threshold: float = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.75"))
    self_consistency_samples: int = int(os.environ.get("SELF_CONSISTENCY_SAMPLES", "1"))
    max_extraction_retries: int = int(os.environ.get("MAX_EXTRACTION_RETRIES", "2"))
    mask_pii: bool = _env_bool("MASK_PII", True)
    force_offline: bool = _env_bool("FORCE_OFFLINE", False)

    # --- Observabilidad ---
    langfuse_public_key: str | None = os.environ.get("LANGFUSE_PUBLIC_KEY")

    def use_textract(self) -> bool:
        return not self.force_offline and bool(self.aws_region)

    def use_bedrock(self) -> bool:
        return not self.force_offline and bool(self.bedrock_model_id and self.aws_region)

    def use_anthropic(self) -> bool:
        return not self.force_offline and bool(self.anthropic_api_key)

    def use_groq(self) -> bool:
        return not self.force_offline and bool(self.groq_api_key)

    def use_sagemaker(self) -> bool:
        return not self.force_offline and bool(self.sagemaker_endpoint_name and self.sagemaker_region)

    def use_distilled(self) -> bool:
        return not self.force_offline and bool(self.distilled_model_path)

    def use_st_embeddings(self) -> bool:
        return not self.force_offline and bool(self.embedding_model_name)

    def use_external_warehouse(self) -> bool:
        return not self.force_offline and bool(self.warehouse_dsn)

    def describe_mode(self) -> dict[str, str]:
        """Resumen legible de qué proveedor se usará en cada capa."""
        if self.use_textract():
            ocr = "AWS Textract"
        else:
            ocr = "Local (pdfplumber)"

        if self.use_distilled():
            extractor = f"Modelo destilado ({self.distilled_model_path})"
        elif self.use_sagemaker():
            extractor = f"SageMaker endpoint ({self.sagemaker_endpoint_name})"
        elif self.use_bedrock():
            extractor = f"AWS Bedrock ({self.bedrock_model_id})"
        elif self.use_groq():
            extractor = f"Groq ({self.groq_model})"
        elif self.use_anthropic():
            extractor = f"Anthropic API ({self.anthropic_model})"
        else:
            extractor = "Heurístico (fallback offline)"

        classifier = (
            f"Modelo fine-tuneado ({self.classifier_model_path})"
            if (self.classifier_model_path and not self.force_offline)
            else "Heurístico (fallback offline)"
        )
        embeddings = (
            f"sentence-transformers ({self.embedding_model_name})"
            if self.use_st_embeddings()
            else "TF-IDF (fallback offline)"
        )
        warehouse = (
            f"Externo ({self.warehouse_dsn.split('@')[-1] if self.warehouse_dsn else ''})"
            if self.use_external_warehouse()
            else f"SQLite ({self.sqlite_path})"
        )
        return {
            "OCR": ocr,
            "Clasificador": classifier,
            "Extractor": extractor,
            "Embeddings/RAG": embeddings,
            "Warehouse": warehouse,
        }


SETTINGS = Settings()
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
