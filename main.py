"""
FastAPI server para el pipeline de inteligencia documental.
Expone un endpoint /extract que recibe un PDF de boleta/factura,
lo procesa con el pipeline offline y devuelve los datos extraídos.

Inicio:
    python start_pipeline.py
    o: uvicorn main:app --host 0.0.0.0 --port 5000 --reload
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

# Forzar modo offline: usa pdfplumber + extractor heurístico (sin AWS ni APIs)
os.environ.setdefault("FORCE_OFFLINE", "1")

import asyncio
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

_executor = ThreadPoolExecutor(max_workers=4)

from src.config import SETTINGS
from src.pipeline import DocumentPipeline
from schemas.base import DocumentType
from schemas.invoice import Invoice

# ── Inicializar pipeline al arrancar (una sola vez) ───────────────────────────
pipeline = DocumentPipeline(SETTINGS)

app = FastAPI(
    title="DEVIOZ — Document Intelligence Pipeline",
    description="Extrae datos de boletas de farmacia mediante OCR + IA heurística.",
    version="1.0.0",
)

# Orígenes permitidos: solo localhost en sus variantes habituales de desarrollo.
# Agrega tu dominio de producción aquí cuando corresponda.
_ALLOWED_ORIGINS = [
    "http://localhost",
    "http://localhost:80",
    "http://localhost:8000",
    "http://localhost:8080",
    "http://127.0.0.1",
    "http://127.0.0.1:80",
    "http://127.0.0.1:8000",
    "http://localhost/Farmaciadevoz/public",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Pipeline-Key"],
)

# Serve static files (public web interface)
_STATIC_DIR = Path(__file__).parent / "static"
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index():
    """Serve the public web interface."""
    index = _STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return JSONResponse({"status": "ok", "message": "DEVIOZ Doc Intelligence Pipeline"})

# ── API Key (opcional pero recomendada) ───────────────────────────────────────
# Si PIPELINE_API_KEY está definida en .env, todos los endpoints POST la exigen
# en el header X-Pipeline-Key. Si no está definida, se omite la verificación
# para no romper instalaciones existentes sin configurar.
_PIPELINE_API_KEY: str | None = os.environ.get("PIPELINE_API_KEY") or None


def _verify_api_key(x_pipeline_key: str | None) -> None:
    """Lanza 401 si la API key está configurada y el header no coincide."""
    if _PIPELINE_API_KEY and x_pipeline_key != _PIPELINE_API_KEY:
        raise HTTPException(status_code=401, detail="X-Pipeline-Key inválida o ausente.")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_pharmacy_items(pdf_path: str) -> list[dict]:
    """
    Extracción directa de líneas de productos en la boleta DEVIOZ
    usando pdfplumber como fallback si el extractor heurístico no
    detecta line_items (formato de tabla propio del PDF generado).
    """
    try:
        import pdfplumber
        import re

        items: list[dict] = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                for line in text.splitlines():
                    # Detecta líneas: "Nombre del medicamento qty S/ precio S/ subtotal"
                    # pdfplumber puede usar espacios simples o dobles entre columnas
                    m = re.match(
                        r"^(.+?)\s+(\d+)\s+S/\s*([\d,.]+)\s+S/\s*([\d,.]+)\s*$",
                        line.strip(),
                        re.IGNORECASE,
                    )
                    if m:
                        items.append({
                            "nombre":           m.group(1).strip(),
                            "cantidad":         int(m.group(2)),
                            "precio_unitario":  float(m.group(3).replace(",", "")),
                            "subtotal":         float(m.group(4).replace(",", "")),
                        })
        return items
    except Exception:
        return []


def _parse_invoice_result(result, pdf_path: str) -> dict:
    """Transforma un ProcessResult a dict normalizado para la respuesta."""
    doc = result.document

    # Si el pipeline extrajo un Invoice con line_items, úsalos
    line_items_from_pipeline: list[dict] = []
    if doc is not None and result.document_type == DocumentType.INVOICE:
        invoice: Invoice = doc
        for item in (invoice.line_items or []):
            line_items_from_pipeline.append({
                "nombre":          item.description,
                "cantidad":        item.quantity,
                "precio_unitario": item.unit_price,
                "subtotal":        item.amount,
            })

    # Si el pipeline no detectó items, intentar extracción directa del PDF
    medicamentos = line_items_from_pipeline or _extract_pharmacy_items(pdf_path)

    # Primer medicamento (para retrocompat. con campos planos que usa Laravel)
    first = medicamentos[0] if medicamentos else {}

    # Totales: desde el doc Invoice si está disponible
    subtotal = float(getattr(doc, "subtotal", 0) or 0) if doc else 0.0
    igv      = float(getattr(doc, "tax",      0) or 0) if doc else 0.0
    total    = float(getattr(doc, "total",     0) or 0) if doc else 0.0

    return {
        # Campos planos (compatibilidad con AdminSalesController)
        "medicamento":     first.get("nombre"),
        "cantidad":        first.get("cantidad"),
        "precio":          first.get("precio_unitario"),
        "total_extraido":  total or (subtotal + igv),

        # Array completo de medicamentos
        "medicamentos": medicamentos,

        # Metadata del pipeline
        "pipeline": {
            "document_type":   result.document_type.value,
            "confidence":      result.classifier_confidence,
            "extractor":       result.document.meta.extractor if (doc and doc.meta) else "unknown",
            "route":           result.route,
            "attempts":        result.attempts,
            "subtotal":        subtotal,
            "igv":             igv,
            "total":           total,
        },
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Verifica que el servidor está activo."""
    mode = SETTINGS.describe_mode()
    return {
        "status": "ok",
        "mode":   mode,
        "force_offline": SETTINGS.force_offline,
    }


@app.post("/extract")
async def extract_receipt(
    file: UploadFile = File(..., description="PDF de la boleta de farmacia"),
    order_id: int | None = Form(default=None, description="ID de la orden en DEVIOZ"),
    x_pipeline_key: str | None = Header(default=None),
):
    """
    Recibe un PDF de boleta, lo procesa con el pipeline y devuelve
    los datos estructurados: medicamentos, cantidades, precios y totales.
    """
    _verify_api_key(x_pipeline_key)
    tmp_path: str | None = None
    try:
        # Guardar el PDF recibido en un archivo temporal
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        # Procesar con el pipeline (con fallback directo si falla la validación)
        pipeline_data: dict | None = None
        pipeline_meta: dict = {}

        try:
            result = pipeline.process_document(tmp_path)
            if not result.error:
                pipeline_data = _parse_invoice_result(result, tmp_path)
                pipeline_meta = pipeline_data.pop("pipeline", {})
        except Exception as pipeline_exc:
            logging.warning("Pipeline primary extractor failed, falling back to pdfplumber: %s", pipeline_exc)

        # Fallback: extracción directa de la boleta DEVIOZ con pdfplumber
        if pipeline_data is None:
            medicamentos = _extract_pharmacy_items(tmp_path)
            first = medicamentos[0] if medicamentos else {}
            total_val = sum(m.get("subtotal", 0) for m in medicamentos)
            pipeline_data = {
                "medicamento":    first.get("nombre"),
                "cantidad":       first.get("cantidad"),
                "precio":         first.get("precio_unitario"),
                "total_extraido": total_val,
                "medicamentos":   medicamentos,
            }
            pipeline_meta = {
                "document_type": "invoice",
                "confidence":    0.5,
                "extractor":     "pdfplumber-fallback",
                "route":         "fallback",
                "attempts":      1,
                "subtotal":      round(total_val / 1.18, 2),
                "igv":           round(total_val - total_val / 1.18, 2),
                "total":         total_val,
            }

        return JSONResponse(
            {
                "status":   "success",
                "order_id": order_id,
                **pipeline_data,
                "pipeline": pipeline_meta,
            }
        )

    except Exception as exc:
        return JSONResponse(
            {
                "status":   "error",
                "order_id": order_id,
                "message":  str(exc),
            },
            status_code=400,
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# ── Endpoint: Agentes CrewAI ──────────────────────────────────────────────────

@app.post("/agentes/analizar")
async def analizar_con_agentes(
    file: UploadFile = File(..., description="PDF de boleta farmacéutica"),
    order_id: int | None = Form(default=None),
    x_pipeline_key: str | None = Header(default=None),
):
    """
    Envía una boleta PDF a los 3 agentes CrewAI para análisis completo:
    Extractor → Analizador → Estratega de Negocio.
    """
    _verify_api_key(x_pipeline_key)
    tmp_path: str | None = None
    try:
        from src.agents.crew_manager import CrewManager

        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        # Extraer texto del PDF
        try:
            import pdfplumber
            texto = ""
            with pdfplumber.open(tmp_path) as pdf:
                for page in pdf.pages:
                    texto += (page.extract_text() or "") + "\n"
        except Exception:
            texto = f"PDF recibido (order_id={order_id}). Contenido no extraíble en modo offline."

        # Ejecutar pipeline de agentes en thread pool (CrewAI es síncrono)
        def _run_crew():
            manager = CrewManager()
            return manager.procesar_boleta_con_streaming(texto)

        loop = asyncio.get_running_loop()
        resultado = await loop.run_in_executor(_executor, _run_crew)

        # Persistir en BD local del pipeline (histórico Streamlit)
        try:
            from src.database import guardar_analisis
            ext = resultado.get("extraccion", {}) or {}
            guardar_analisis(
                cliente       = ext.get("cliente") or f"Orden DEVIOZ #{order_id}",
                numero_boleta = ext.get("numero_boleta") or f"DV-{order_id}",
                total_boleta  = float(ext.get("total") or 0),
                medicamentos  = ext.get("medicamentos") or [],
                resultado_json= resultado,
                extraccion    = ext,
                analisis      = resultado.get("analisis", {}),
                insights      = resultado.get("insights", {}),
                notas         = f"Análisis automático vía webhook DEVIOZ (orden #{order_id})",
            )
        except Exception:
            pass  # no romper si la BD local falla

        # Sincronizar resultado en MySQL (devioz_db) para visibilidad en Laravel
        try:
            from src.mysql_bridge import guardar_en_mysql
            ext = resultado.get("extraccion", {}) or {}
            guardar_en_mysql(
                resultado_json   = resultado,
                extraccion       = ext,
                analisis         = resultado.get("analisis", {}),
                insights         = resultado.get("insights", {}),
                original_filename= getattr(file, "filename", None),
                order_id         = order_id,
            )
        except Exception:
            pass

        return JSONResponse({
            "status":   "success",
            "order_id": order_id,
            "agentes":  resultado,
        })

    except Exception as exc:
        return JSONResponse(
            {"status": "error", "order_id": order_id, "message": str(exc)},
            status_code=400,
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/agentes/analizar-json")
async def analizar_orden_json(
    order_id: int | None = Form(default=None),
    order_json: str = Form(..., description="JSON con datos de la orden DEVIOZ"),
    file: UploadFile | None = File(default=None),
    x_pipeline_key: str | None = Header(default=None),
):
    """
    Acepta datos de orden en JSON (sin necesidad de PDF).
    Construye un texto de boleta y lo procesa con los 3 agentes CrewAI.
    """
    _verify_api_key(x_pipeline_key)
    try:
        import json as _json
        from src.agents.crew_manager import CrewManager

        orden = _json.loads(order_json)

        # Construir texto de boleta a partir del JSON
        lineas = [
            "FARMACIA DEVIOZ — BOLETA DE VENTA",
            f"Orden: {orden.get('order_number', f'DV-{order_id}')}",
            f"Cliente: {orden.get('cliente', 'Cliente')}",
            "-" * 50,
            "Producto                    Cant  Precio  Subtotal",
            "-" * 50,
        ]
        for med in orden.get("medicamentos", []):
            nombre   = str(med.get("nombre", ""))[:26]
            qty      = med.get("cantidad", 1)
            precio   = med.get("precio_unitario", 0)
            subtotal = med.get("subtotal", qty * precio)
            lineas.append(
                f"{nombre:<26} {qty:>4}  S/ {precio:>6.2f}  S/ {subtotal:>7.2f}"
            )
        lineas += [
            "-" * 50,
            f"Subtotal: S/ {orden.get('subtotal', 0):.2f}",
            f"IGV (18%): S/ {orden.get('igv', 0):.2f}",
            f"TOTAL: S/ {orden.get('total', 0):.2f}",
        ]
        texto = "\n".join(lineas)

        def _run_agents():
            manager = CrewManager()
            return manager.procesar_boleta_con_streaming(texto)

        loop = asyncio.get_running_loop()
        resultado = await loop.run_in_executor(_executor, _run_agents)

        try:
            from src.database import guardar_analisis
            ext = resultado.get("extraccion", {}) or {}
            guardar_analisis(
                cliente       = orden.get("cliente") or f"Orden DEVIOZ #{order_id}",
                numero_boleta = orden.get("order_number") or f"DV-{order_id}",
                total_boleta  = float(orden.get("total") or 0),
                medicamentos  = orden.get("medicamentos") or [],
                resultado_json= resultado,
                extraccion    = ext,
                analisis      = resultado.get("analisis", {}),
                insights      = resultado.get("insights", {}),
                notas         = f"Análisis automático vía webhook DEVIOZ (orden #{order_id})",
            )
        except Exception:
            pass

        # Sincronizar resultado en MySQL (devioz_db) para visibilidad en Laravel
        try:
            from src.mysql_bridge import guardar_en_mysql
            ext = resultado.get("extraccion", {}) or {}
            guardar_en_mysql(
                resultado_json   = resultado,
                extraccion       = ext,
                analisis         = resultado.get("analisis", {}),
                insights         = resultado.get("insights", {}),
                original_filename= None,
                order_id         = order_id,
            )
        except Exception:
            pass

        return JSONResponse({
            "status":   "success",
            "order_id": order_id,
            "agentes":  resultado,
        })

    except Exception as exc:
        return JSONResponse(
            {"status": "error", "order_id": order_id, "message": str(exc)},
            status_code=400,
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=5000, reload=True)
