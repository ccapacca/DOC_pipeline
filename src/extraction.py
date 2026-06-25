"""Capa de extracción: documento (texto) -> objeto estructurado validado.

Implementaciones (interfaz común `BaseExtractor.extract`):
  * HeuristicExtractor : regex sobre el formato sintético. Fallback offline; corre ya.
  * AnthropicExtractor : LLM vía API de Anthropic con *tool use* (salida estructurada).
  * BedrockExtractor   : el mismo patrón sobre AWS Bedrock (boto3).
  * DistilledExtractor : tu modelo pequeño fine-tuneado (transformers / vLLM).

Todas devuelven una instancia Pydantic del esquema correcto, con metadatos de
extracción. Las reglas de calidad se aplican después, en src/validation.py.
"""
from __future__ import annotations

import abc
import json
import re
from datetime import date
from typing import Any

from pydantic import ValidationError

from schemas import DocumentType, schema_for
from schemas.base import BaseDocument, ExtractionMeta
from src.config import SETTINGS, Settings

# --------------------------------------------------------------------------- #
# Helpers compartidos por los extractores LLM
# --------------------------------------------------------------------------- #

EXTRACTION_SYSTEM = (
    "Eres un extractor de datos de documentos empresariales. Extrae ÚNICAMENTE "
    "la información presente en el documento. Si un campo no aparece, déjalo nulo. "
    "NO inventes valores. Devuelve los datos llamando a la herramienta provista."
)


def _build_prompt(text: str, document_type: DocumentType) -> str:
    return (
        f"Tipo de documento: {document_type.value}.\n"
        "Extrae los campos definidos por la herramienta a partir del siguiente "
        "documento (proveniente de OCR):\n\n"
        f"<documento>\n{text}\n</documento>"
    )


def _first_json_object(s: str) -> dict[str, Any]:
    """Extrae el primer objeto JSON balanceado de un string (robustez offline)."""
    start = s.find("{")
    if start == -1:
        raise ValueError("No se encontró JSON en la salida del modelo")
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(s[start : i + 1])
    raise ValueError("JSON no balanceado en la salida del modelo")


def _coerce(document_type: DocumentType, data: dict[str, Any], extractor: str, source_uri: str) -> BaseDocument:
    """Valida el dict contra el esquema Pydantic y adjunta metadatos."""
    model_cls = schema_for(document_type)
    data = dict(data)
    data.pop("meta", None)
    obj = model_cls.model_validate(data)
    obj.meta = ExtractionMeta(
        source_uri=source_uri,
        document_type=document_type,
        extractor=extractor,
    )
    return obj


# --------------------------------------------------------------------------- #
# Interfaz
# --------------------------------------------------------------------------- #


class BaseExtractor(abc.ABC):
    name = "base"

    @abc.abstractmethod
    def extract(self, text: str, document_type: DocumentType, source_uri: str = "") -> BaseDocument: ...


# --------------------------------------------------------------------------- #
# Fallback offline: extracción heurística sobre el formato sintético
# --------------------------------------------------------------------------- #


class HeuristicExtractor(BaseExtractor):
    """Parsea el layout sintético etiquetado. NO generaliza a layouts arbitrarios
    (eso es justo lo que aporta el LLM); existe para correr la demo sin cloud.
    """

    name = "heuristic"

    @staticmethod
    def _grab(text: str, *labels: str) -> str | None:
        for label in labels:
            m = re.search(rf"{label}\s*[:\-]\s*(.+)", text, re.IGNORECASE)
            if m:
                return m.group(1).strip()
        return None

    @staticmethod
    def _num(val: str | None) -> float | None:
        if not val:
            return None
        m = re.search(r"-?\d[\d,]*\.?\d*", val.replace(",", ""))
        return float(m.group()) if m else None

    @staticmethod
    def _date(val: str | None):
        if not val:
            return None
        m = re.search(r"\d{4}-\d{2}-\d{2}", val)
        return m.group() if m else None

    def extract(self, text: str, document_type: DocumentType, source_uri: str = "") -> BaseDocument:
        if document_type == DocumentType.INVOICE:
            data = self._invoice(text)
        elif document_type == DocumentType.CONTRACT:
            data = self._contract(text)
        elif document_type == DocumentType.REPORT:
            data = self._report(text)
        else:
            raise ValueError(f"HeuristicExtractor no soporta {document_type}")
        return _coerce(document_type, data, self.name, source_uri)

    def _invoice(self, text: str) -> dict[str, Any]:
        items = []
        for line in text.splitlines():
            # filas "n | descripción | qty | unit | amount"
            parts = [p.strip() for p in line.split("|")]
            if len(parts) == 5 and parts[0].isdigit():
                items.append(
                    {
                        "description": parts[1],
                        "quantity": self._num(parts[2]) or 0,
                        "unit_price": self._num(parts[3]) or 0,
                        "amount": self._num(parts[4]) or 0,
                    }
                )
        return {
            "invoice_number": self._grab(text, "N° Factura", "Nro Factura", "Invoice", "Boleta", "Factura") or "BOLETA-DEVIOZ",
            "issue_date": self._date(self._grab(text, "Fecha de emisión", "Fecha emision", "Emisión", "Fecha")),
            "due_date": self._date(self._grab(text, "Vencimiento", "Due")),
            "vendor_name": self._grab(text, "Emisor", "Vendor", "Razón social", "Farmacia") or "DEVIOZ Farmacia Digital",
            "vendor_tax_id": self._grab(text, "RUC", "NIT", "Tax ID"),
            "customer_name": self._grab(text, "Cliente", "Customer"),
            "currency": (self._grab(text, "Moneda", "Currency") or "PEN")[:3].upper(),
            "subtotal": self._num(self._grab(text, "Subtotal")) or 0,
            "tax": self._num(self._grab(text, r"IGV.*?", "Impuesto", "Tax")) or 0,
            "total": self._num(self._grab(text, "Total a pagar", "Total")) or 0,
            "line_items": items,
        }

    def _contract(self, text: str) -> dict[str, Any]:
        parties = []
        for role, label in [("Arrendador", "Arrendador"), ("Arrendatario", "Arrendatario"),
                            ("Proveedor", "Proveedor"), ("Cliente", "Cliente")]:
            val = self._grab(text, label)
            if val:
                parties.append({"name": val, "role": role})
        return {
            "contract_id": self._grab(text, "N° Contrato", "Contrato N", "Contract"),
            "title": self._grab(text, "Título", "Title", "Objeto"),
            "parties": parties,
            "effective_date": self._date(self._grab(text, "Vigencia desde", "Inicio", "Effective")),
            "expiration_date": self._date(self._grab(text, "Vigencia hasta", "Fin", "Expiration")),
            "contract_value": self._num(self._grab(text, "Valor del contrato", "Valor", "Value")),
            "currency": (self._grab(text, "Moneda", "Currency") or "PEN")[:3].upper(),
            "governing_law": self._grab(text, "Ley aplicable", "Jurisdicción", "Governing"),
            "termination_clause": self._grab(text, "Cláusula de rescisión", "Rescisión"),
        }

    def _report(self, text: str) -> dict[str, Any]:
        metrics = []
        for line in text.splitlines():
            m = re.match(r"\s*-\s*(.+?):\s*([\d,.]+)\s*(\S+)?\s*$", line)
            if m:
                metrics.append(
                    {"name": m.group(1).strip(), "value": self._num(m.group(2)) or 0, "unit": m.group(3)}
                )
        return {
            "report_id": self._grab(text, "ID Reporte", "Report ID"),
            "title": self._grab(text, "Título", "Title") or "Reporte",
            "author": self._grab(text, "Autor", "Author"),
            "period_start": self._date(self._grab(text, "Periodo desde", "Inicio")),
            "period_end": self._date(self._grab(text, "Periodo hasta", "Fin")),
            "department": self._grab(text, "Área", "Departamento", "Department"),
            "summary": self._grab(text, "Resumen ejecutivo", "Resumen", "Summary"),
            "metrics": metrics,
        }


# --------------------------------------------------------------------------- #
# Extractores LLM (tool use / salida estructurada)
# --------------------------------------------------------------------------- #


class AnthropicExtractor(BaseExtractor):
    """Extracción con la API de Anthropic usando *tool use* para forzar el esquema."""

    name = "anthropic"

    def __init__(self, settings: Settings = SETTINGS):
        import anthropic  # import perezoso

        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.anthropic_model

    def extract(self, text: str, document_type: DocumentType, source_uri: str = "") -> BaseDocument:
        model_cls = schema_for(document_type)
        tool = {
            "name": "emit_document",
            "description": f"Devuelve los campos estructurados del {document_type.value}.",
            "input_schema": model_cls.model_json_schema(),
        }
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=EXTRACTION_SYSTEM,
            tools=[tool],
            tool_choice={"type": "tool", "name": "emit_document"},
            messages=[{"role": "user", "content": _build_prompt(text, document_type)}],
        )
        tool_input = next(
            (b.input for b in resp.content if getattr(b, "type", None) == "tool_use"), None
        )
        if tool_input is None:
            raise ValueError("El modelo no devolvió tool_use")
        return _coerce(document_type, tool_input, self.name, source_uri)


class BedrockExtractor(BaseExtractor):
    """El mismo patrón de tool use, pero sobre AWS Bedrock (modelos Claude)."""

    name = "bedrock"

    def __init__(self, settings: Settings = SETTINGS):
        import boto3  # import perezoso

        self.client = boto3.client("bedrock-runtime", region_name=settings.aws_region)
        self.model_id = settings.bedrock_model_id

    def extract(self, text: str, document_type: DocumentType, source_uri: str = "") -> BaseDocument:
        model_cls = schema_for(document_type)
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2048,
            "system": EXTRACTION_SYSTEM,
            "tools": [
                {
                    "name": "emit_document",
                    "description": f"Devuelve los campos estructurados del {document_type.value}.",
                    "input_schema": model_cls.model_json_schema(),
                }
            ],
            "tool_choice": {"type": "tool", "name": "emit_document"},
            "messages": [{"role": "user", "content": _build_prompt(text, document_type)}],
        }
        resp = self.client.invoke_model(modelId=self.model_id, body=json.dumps(body))
        payload = json.loads(resp["body"].read())
        tool_input = next(
            (b["input"] for b in payload.get("content", []) if b.get("type") == "tool_use"), None
        )
        if tool_input is None:
            raise ValueError("Bedrock no devolvió tool_use")
        return _coerce(document_type, tool_input, self.name, source_uri)


class GroqExtractor(BaseExtractor):
    """Extracción con Groq usando tool use (formato OpenAI-compatible)."""

    name = "groq"

    def __init__(self, settings: Settings = SETTINGS):
        from groq import Groq

        self.client = Groq(api_key=settings.groq_api_key)
        self.model = settings.groq_model

    def extract(self, text: str, document_type: DocumentType, source_uri: str = "") -> BaseDocument:
        model_cls = schema_for(document_type)
        tool = {
            "type": "function",
            "function": {
                "name": "emit_document",
                "description": f"Devuelve los campos estructurados del {document_type.value}.",
                "parameters": model_cls.model_json_schema(),
            },
        }
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=2048,
            temperature=0.0,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM},
                {"role": "user", "content": _build_prompt(text, document_type)},
            ],
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": "emit_document"}},
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            raise ValueError("Groq no devolvió tool_calls")
        tool_input = json.loads(msg.tool_calls[0].function.arguments)
        return _coerce(document_type, tool_input, self.name, source_uri)


class SageMakerExtractor(BaseExtractor):
    """Extracción contra un endpoint de Amazon SageMaker.

    Asume que el endpoint sirve un modelo de generación de texto vía el
    contenedor Hugging Face TGI (Text Generation Inference), que expone
    un protocolo OpenAI-compatible bajo `/v1/chat/completions` cuando se
    usa MESSAGES_API_ENABLED=true. Pedimos JSON estructurado con guided
    decoding (grammar) si está disponible, o con un prompt estricto en
    caso contrario.

    Esta clase es la "última milla" del camino de destilación: el modelo
    pequeño ya fue entrenado en SageMaker Training y servido en un
    endpoint; aquí se consume.
    """

    name = "sagemaker"

    def __init__(self, settings: Settings = SETTINGS):
        import boto3  # import perezoso

        self.runtime = boto3.client("sagemaker-runtime", region_name=settings.sagemaker_region)
        self.endpoint = settings.sagemaker_endpoint_name

    def extract(self, text: str, document_type: DocumentType, source_uri: str = "") -> BaseDocument:
        model_cls = schema_for(document_type)
        schema_json = json.dumps(model_cls.model_json_schema(), ensure_ascii=False)
        prompt = (
            f"{EXTRACTION_SYSTEM}\n\n{_build_prompt(text, document_type)}\n\n"
            f"Responde SOLO con un JSON que cumpla este esquema:\n{schema_json}\nJSON:"
        )
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 1024,
                "temperature": 0.0,
                "return_full_text": False,
                # Si el contenedor soporta guided JSON (TGI >=1.4 con outlines/xgrammar):
                "grammar": {"type": "json", "value": model_cls.model_json_schema()},
            },
        }
        resp = self.runtime.invoke_endpoint(
            EndpointName=self.endpoint,
            ContentType="application/json",
            Body=json.dumps(payload),
        )
        body = json.loads(resp["Body"].read())
        # TGI puede devolver [{generated_text: "..."}] o {generated_text: "..."}
        if isinstance(body, list) and body:
            generated = body[0].get("generated_text", "")
        elif isinstance(body, dict):
            generated = body.get("generated_text", "")
        else:
            generated = ""
        try:
            data = json.loads(generated)
        except json.JSONDecodeError:
            # Fallback robusto si el modelo añadió texto extra
            data = _first_json_object(generated)
        return _coerce(document_type, data, self.name, source_uri)


class DistilledExtractor(BaseExtractor):
    """Modelo pequeño fine-tuneado (camino B: destilación).

    Genera JSON que valida contra el esquema. En producción usa vLLM con
    `guided_json` (decodificación restringida -> JSON SIEMPRE válido); aquí se
    incluye también un camino transformers + parseo robusto como respaldo.
    Requiere pesos descargables; corre en tu GPU, no en el sandbox.
    """

    name = "distilled"

    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings
        self.model_path = settings.distilled_model_path
        self._use_vllm = False
        try:
            from vllm import LLM  # type: ignore

            self.llm = LLM(model=self.model_path)
            self._use_vllm = True
        except Exception:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # import perezoso

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, device_map="auto")

    def extract(self, text: str, document_type: DocumentType, source_uri: str = "") -> BaseDocument:
        model_cls = schema_for(document_type)
        schema_json = json.dumps(model_cls.model_json_schema())
        prompt = (
            f"{EXTRACTION_SYSTEM}\n\n{_build_prompt(text, document_type)}\n\n"
            f"Responde SOLO con un JSON que cumpla este esquema:\n{schema_json}\nJSON:"
        )
        if self._use_vllm:
            from vllm import SamplingParams  # type: ignore
            from vllm.sampling_params import GuidedDecodingParams  # type: ignore

            guided = GuidedDecodingParams(json=model_cls.model_json_schema())
            params = SamplingParams(max_tokens=1024, temperature=0.0, guided_decoding=guided)
            out = self.llm.generate([prompt], params)[0].outputs[0].text
            data = json.loads(out)
        else:
            import torch  # noqa: F401

            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            gen = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            out = self.tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            data = _first_json_object(out)
        return _coerce(document_type, data, self.name, source_uri)


# --------------------------------------------------------------------------- #
# Factory + self-consistency
# --------------------------------------------------------------------------- #


def get_extractor(settings: Settings = SETTINGS) -> BaseExtractor:
    """Prioridad: distilled -> sagemaker -> bedrock -> groq -> anthropic -> heurístico."""
    if settings.use_distilled():
        try:
            return DistilledExtractor(settings)
        except Exception as exc:  # noqa: BLE001
            print(f"[extractor] Modelo destilado no disponible ({exc}).")
    if settings.use_sagemaker():
        try:
            return SageMakerExtractor(settings)
        except Exception as exc:  # noqa: BLE001
            print(f"[extractor] SageMaker no disponible ({exc}).")
    if settings.use_bedrock():
        try:
            return BedrockExtractor(settings)
        except Exception as exc:  # noqa: BLE001
            print(f"[extractor] Bedrock no disponible ({exc}).")
    if settings.use_groq():
        try:
            return GroqExtractor(settings)
        except Exception as exc:  # noqa: BLE001
            print(f"[extractor] Groq no disponible ({exc}).")
    if settings.use_anthropic():
        try:
            return AnthropicExtractor(settings)
        except Exception as exc:  # noqa: BLE001
            print(f"[extractor] Anthropic no disponible ({exc}).")
    return HeuristicExtractor()
