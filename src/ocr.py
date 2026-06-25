"""Capa de OCR.

Convierte un documento (PDF/imagen) a texto. En producción usa Amazon Textract
(que además preserva layout, tablas y pares clave-valor); offline usa pdfplumber.

El patrón de referencia de AWS para procesamiento documental (IDP) pone Textract
ANTES del LLM precisamente porque entrega un input mucho más limpio.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path

from src.config import SETTINGS, Settings


@dataclass
class OCRResult:
    text: str
    source_uri: str
    engine: str = "unknown"
    key_values: dict[str, str] = field(default_factory=dict)  # pares clave-valor (Textract FORMS)
    pages: int = 1


class BaseOCR(abc.ABC):
    name: str = "base"

    @abc.abstractmethod
    def extract_text(self, path: str | Path) -> OCRResult: ...


class LocalOCR(BaseOCR):
    """OCR offline con pdfplumber (texto + tablas básicas). Sin dependencias cloud."""

    name = "local"

    def extract_text(self, path: str | Path) -> OCRResult:
        path = str(path)
        # Si es un .txt (texto ya extraído / fixture), lo leemos directo.
        if path.lower().endswith(".txt"):
            text = Path(path).read_text(encoding="utf-8")
            return OCRResult(text=text, source_uri=path, engine=self.name, pages=1)

        import pdfplumber  # import perezoso

        parts: list[str] = []
        n_pages = 0
        with pdfplumber.open(path) as pdf:
            n_pages = len(pdf.pages)
            for page in pdf.pages:
                parts.append(page.extract_text() or "")
        return OCRResult(
            text="\n".join(parts),
            source_uri=path,
            engine=self.name,
            pages=n_pages,
        )


class TextractOCR(BaseOCR):
    """Adaptador de Amazon Textract (AnalyzeDocument con FORMS + TABLES).

    Requiere credenciales AWS y `boto3`. No se ejecuta en el sandbox offline,
    pero corre tal cual en tu entorno con `AWS_REGION` configurado.
    """

    name = "textract"

    def __init__(self, settings: Settings = SETTINGS):
        import boto3  # import perezoso

        self.client = boto3.client("textract", region_name=settings.aws_region)

    def extract_text(self, path: str | Path) -> OCRResult:
        path = str(path)
        with open(path, "rb") as fh:
            payload = fh.read()
        resp = self.client.analyze_document(
            Document={"Bytes": payload},
            FeatureTypes=["FORMS", "TABLES"],
        )
        blocks = resp.get("Blocks", [])
        text = self._lines_to_text(blocks)
        key_values = self._extract_key_values(blocks)
        return OCRResult(text=text, source_uri=path, engine=self.name, key_values=key_values)

    @staticmethod
    def _lines_to_text(blocks: list[dict]) -> str:
        return "\n".join(b["Text"] for b in blocks if b.get("BlockType") == "LINE" and "Text" in b)

    @staticmethod
    def _extract_key_values(blocks: list[dict]) -> dict[str, str]:
        block_map = {b["Id"]: b for b in blocks}
        kvs: dict[str, str] = {}

        def words(block: dict) -> str:
            out = []
            for rel in block.get("Relationships", []):
                if rel["Type"] == "CHILD":
                    for cid in rel["Ids"]:
                        child = block_map.get(cid, {})
                        if child.get("BlockType") in {"WORD", "SELECTION_ELEMENT"}:
                            out.append(child.get("Text", ""))
            return " ".join(out).strip()

        for block in blocks:
            if block.get("BlockType") == "KEY_VALUE_SET" and "KEY" in block.get("EntityTypes", []):
                key_text = words(block)
                value_text = ""
                for rel in block.get("Relationships", []):
                    if rel["Type"] == "VALUE":
                        for vid in rel["Ids"]:
                            value_text = words(block_map.get(vid, {}))
                if key_text:
                    kvs[key_text] = value_text
        return kvs


def get_ocr(settings: Settings = SETTINGS) -> BaseOCR:
    """Factory: elige Textract si AWS está configurado, si no LocalOCR."""
    if settings.use_textract():
        try:
            return TextractOCR(settings)
        except Exception as exc:  # noqa: BLE001
            print(f"[ocr] Textract no disponible ({exc}); usando LocalOCR.")
    return LocalOCR()
