"""Plataforma de Inteligencia Documental — interfaz Streamlit.

    streamlit run app/streamlit_app.py

Funciona en modo offline por defecto. Los proveedores de producción
(Textract, Bedrock, embeddings densos) se activan automáticamente cuando
se definen las variables de entorno correspondientes.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.config import SETTINGS  # noqa: E402
from src.pipeline import DocumentPipeline  # noqa: E402

st.set_page_config(
    page_title="Plataforma de Inteligencia Documental",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Estilos globales ──────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Tipografía base ── */
html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                 "Helvetica Neue", Arial, sans-serif;
}

/* ── Eliminar barra superior de Streamlit ── */
header[data-testid="stHeader"] { display: none !important; }
.block-container { padding-top: 1.6rem !important; max-width: 1280px; }

/* ── Reducir border-radius globalmente ── */
div[data-testid="stMetric"],
div[data-testid="stExpander"],
div[data-testid="stFileUploader"],
div[data-baseweb="select"],
div[data-baseweb="input"] { border-radius: 3px !important; }

.stButton > button {
    border-radius: 3px !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em !important;
    transition: opacity 0.15s ease !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ── Etiquetas de métricas ── */
div[data-testid="stMetricLabel"] p {
    font-weight: 500 !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    color: #6B7280 !important;
}
div[data-testid="stMetricValue"] {
    font-size: 1.65rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
}
div[data-testid="stMetricDelta"] {
    font-size: 0.78rem !important;
}

/* ── Contenedor de cada tarjeta de métrica ── */
div[data-testid="stMetric"] {
    background: #111827 !important;
    border: 1px solid #1F2937 !important;
    border-radius: 3px !important;
    padding: 1rem 1.2rem !important;
}

/* ── Tabs ── */
div[data-testid="stTabs"] > div:first-child {
    border-bottom: 1px solid #1F2937 !important;
    gap: 0 !important;
}
button[data-baseweb="tab"] {
    font-weight: 400 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.01em !important;
    padding: 0.55rem 1.3rem !important;
    border-radius: 0 !important;
    color: #6B7280 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #E5E7EB !important;
    font-weight: 500 !important;
    border-bottom: 2px solid #2563EB !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0D1526 !important;
    border-right: 1px solid #1F2937 !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem !important;
}

/* ── Expanders ── */
div[data-testid="stExpander"] {
    border: 1px solid #1F2937 !important;
    background: #111827 !important;
}
div[data-testid="stExpander"] summary {
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: #D1D5DB !important;
    padding: 0.65rem 0.9rem !important;
}

/* ── Barra de progreso ── */
div[data-testid="stProgress"] > div > div {
    background: #2563EB !important;
    border-radius: 2px !important;
}
div[data-testid="stProgress"] > div {
    background: #1F2937 !important;
    border-radius: 2px !important;
    height: 4px !important;
}

/* ── Selectbox y file uploader ── */
div[data-baseweb="select"] { border-color: #1F2937 !important; }

/* ── Dataframe ── */
div[data-testid="stDataFrame"] {
    border: 1px solid #1F2937 !important;
    border-radius: 3px !important;
}

/* ── Alerts ── */
div[data-testid="stAlert"] { border-radius: 3px !important; }
</style>
""", unsafe_allow_html=True)


# ── Helpers de presentación ───────────────────────────────────────────────────

def _seccion(texto: str) -> None:
    """Encabezado de sección: uppercase, pequeño, gris, con línea."""
    st.markdown(
        f"<p style='font-size:0.68rem; font-weight:600; letter-spacing:0.09em; "
        f"text-transform:uppercase; color:#4B5563; margin:0 0 0.6rem 0;'>"
        f"{texto}</p>",
        unsafe_allow_html=True,
    )


def _badge(texto: str, color: str) -> str:
    """Badge de texto inline: etiqueta pequeña con color de fondo sutil."""
    bg = {"verde": "#052e16", "ambar": "#1c1209", "rojo": "#1f0a0a", "azul": "#0c1a3a"}
    fg = {"verde": "#22C55E", "ambar": "#F59E0B", "rojo": "#EF4444", "azul": "#60A5FA"}
    return (
        f"<span style='background:{bg.get(color,'#1F2937')}; color:{fg.get(color,'#9CA3AF')}; "
        f"font-size:0.68rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; "
        f"padding:0.15rem 0.5rem; border-radius:2px; border:1px solid {fg.get(color,'#9CA3AF')}22;'>"
        f"{texto}</span>"
    )


def _dot(activo: bool) -> str:
    color = "#22C55E" if activo else "#374151"
    return f"<span style='color:{color}; font-size:0.6rem; vertical-align:middle;'>●</span>"


# ── Constantes ────────────────────────────────────────────────────────────────
CONSULTAS_EJEMPLO = [
    "¿Cuánto se facturó en total en el corpus?",
    "¿Cuántas facturas tienen un total superior a 5.000?",
    "¿Qué establece la cláusula de rescisión en los contratos?",
    "¿Cuáles son los proveedores con mayor facturación?",
    "¿Qué métricas reportan los informes ejecutivos?",
]

_PROVEEDORES_ACTIVOS = {
    "Groq", "Anthropic", "Bedrock", "SageMaker", "Textract",
    "sentence-transformers", "fine-tuneado", "destilado", "Externo",
}


def _proveedor_activo(impl: str) -> bool:
    return any(k in impl for k in _PROVEEDORES_ACTIVOS)


# ── Recursos en caché ─────────────────────────────────────────────────────────

@st.cache_resource
def get_pipeline() -> DocumentPipeline:
    return DocumentPipeline(SETTINGS)


@st.cache_resource
def build_corpus(_pipeline: DocumentPipeline) -> int:
    """Indexa samples/ en el warehouse y el retriever RAG (una sola vez)."""
    pdfs = sorted(str(p) for p in (ROOT / "samples").glob("*.pdf"))
    if not pdfs:
        return 0
    _pipeline.run(pdfs)
    return len(pdfs)


def _forzar_reindexado(_pipeline: DocumentPipeline) -> int:
    build_corpus.clear()
    return build_corpus(_pipeline)


# ── Helpers de warehouse (SQLite directo, conexión cerrada tras cada llamada) ─

def _wh_conteos() -> dict:
    path = SETTINGS.sqlite_path
    if not Path(path).exists():
        return {"cargados": 0, "revision": 0, "por_tipo": {}, "conf_media": None}
    try:
        with closing(sqlite3.connect(path)) as conn:
            cargados  = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            revision  = conn.execute("SELECT COUNT(*) FROM review_queue").fetchone()[0]
            por_tipo  = dict(conn.execute(
                "SELECT document_type, COUNT(*) FROM documents GROUP BY document_type"
            ).fetchall())
            conf_row  = conn.execute("SELECT AVG(confidence) FROM documents").fetchone()
        conf_media = round(conf_row[0], 2) if conf_row[0] else None
        return {"cargados": cargados, "revision": revision,
                "por_tipo": por_tipo, "conf_media": conf_media}
    except Exception:
        return {"cargados": 0, "revision": 0, "por_tipo": {}, "conf_media": None}


def _wh_cola_revision() -> list[dict]:
    path = SETTINGS.sqlite_path
    if not Path(path).exists():
        return []
    try:
        with closing(sqlite3.connect(path)) as conn:
            filas = conn.execute(
                "SELECT source_uri, document_type, confidence, issues "
                "FROM review_queue ORDER BY rowid DESC LIMIT 50"
            ).fetchall()
        resultado = []
        for src, tipo, conf, issues_json in filas:
            issues = json.loads(issues_json) if issues_json else []
            motivo = issues[0]["message"] if issues else "—"
            resultado.append({
                "Archivo":          Path(src).name,
                "Tipo":             tipo,
                "Confianza":        f"{conf:.2f}",
                "Incidencia principal": motivo,
            })
        return resultado
    except Exception:
        return []


# ── Inicialización de session state ──────────────────────────────────────────
for _k, _v in [("ultimo_resultado", None), ("texto_consulta", ""), ("ultima_respuesta", None)]:
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── Instanciar pipeline ───────────────────────────────────────────────────────
pipeline = get_pipeline()
conteos  = _wh_conteos()

# ── CABECERA ──────────────────────────────────────────────────────────────────
st.markdown(
    "<div style='margin-bottom:0.2rem;'>"
    "<span style='font-size:1.45rem; font-weight:300; letter-spacing:-0.02em; "
    "color:#F9FAFB;'>Plataforma de Inteligencia Documental</span>"
    "</div>"
    "<div style='font-size:0.78rem; color:#4B5563; letter-spacing:0.04em; "
    "margin-bottom:0.1rem;'>"
    "OCR &nbsp;·&nbsp; Clasificación &nbsp;·&nbsp; Extracción LLM &nbsp;·&nbsp; "
    "Validación &nbsp;·&nbsp; Recuperación semántica"
    "</div>",
    unsafe_allow_html=True,
)
st.divider()

# ── BARRA LATERAL ─────────────────────────────────────────────────────────────
with st.sidebar:
    _seccion("Estado del sistema")
    modo = SETTINGS.describe_mode()
    capas_es = {
        "OCR": "OCR",
        "Clasificador": "Clasificador",
        "Extractor": "Extractor",
        "Embeddings/RAG": "Embeddings / RAG",
        "Warehouse": "Almacén",
    }
    for capa, impl in modo.items():
        activo = _proveedor_activo(impl)
        st.markdown(
            f"<div style='display:flex; align-items:flex-start; gap:0.5rem; "
            f"margin-bottom:0.7rem; padding:0.5rem 0.6rem; "
            f"background:#0D1526; border:1px solid #1F2937; border-radius:3px;'>"
            f"<div style='margin-top:0.15rem;'>{_dot(activo)}</div>"
            f"<div style='line-height:1.35;'>"
            f"<div style='font-size:0.72rem; font-weight:600; color:#6B7280; "
            f"letter-spacing:0.05em; text-transform:uppercase;'>"
            f"{capas_es.get(capa, capa)}</div>"
            f"<div style='font-size:0.82rem; color:#D1D5DB; margin-top:0.1rem;'>{impl}</div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    st.divider()

    _seccion("Corpus")
    indexados = conteos["cargados"] + conteos["revision"]
    st.metric("Documentos indexados", indexados)
    if st.button("Reindexar corpus de muestra", use_container_width=True):
        with st.spinner("Indexando corpus..."):
            try:
                n = _forzar_reindexado(pipeline)
                st.success(f"{n} documentos indexados correctamente.")
            except Exception as exc:
                st.error(f"Error al indexar: {exc}")

    st.divider()
    st.markdown(
        "<p style='font-size:0.7rem; color:#374151; margin:0; line-height:1.6;'>"
        "Plataforma de Inteligencia Documental<br>"
        "<span style='color:#1F2937;'>v0.1 &nbsp;·&nbsp; Pipeline AI/ML</span>"
        "</p>",
        unsafe_allow_html=True,
    )

# ── PESTAÑAS PRINCIPALES ──────────────────────────────────────────────────────
tab_proc, tab_consulta, tab_ops, tab_agentes, tab_dashboard = st.tabs([
    "Procesamiento de documentos",
    "Consultas al corpus",
    "Panel de operaciones",
    "Agentes CrewAI",
    "📊 Dashboard",
])

# ═════════════════════════════════════════════════════════════════════════════
# PESTAÑA 1 — PROCESAMIENTO
# ═════════════════════════════════════════════════════════════════════════════
with tab_proc:
    col_izq, col_der = st.columns([4, 6], gap="large")

    with col_izq:
        _seccion("Origen del documento")
        archivo = st.file_uploader(
            "Seleccione un archivo PDF",
            type=["pdf"],
            label_visibility="visible",
        )
        archivos_muestra = sorted(p.name for p in (ROOT / "samples").glob("*.pdf"))
        seleccion = st.selectbox(
            "O seleccione un documento de muestra",
            ["— ninguno —"] + archivos_muestra,
        )

        ruta_doc = None
        if archivo is not None:
            tmp = Path(tempfile.gettempdir()) / archivo.name
            tmp.write_bytes(archivo.read())
            ruta_doc = str(tmp)
        elif seleccion != "— ninguno —":
            ruta_doc = str(ROOT / "samples" / seleccion)

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        if st.button(
            "Procesar documento",
            type="primary",
            disabled=ruta_doc is None,
            use_container_width=True,
        ):
            with st.spinner("Analizando documento..."):
                try:
                    st.session_state.ultimo_resultado = pipeline.process_document(ruta_doc)
                except Exception as exc:
                    st.error(f"Error durante el procesamiento: {exc}")
                    st.session_state.ultimo_resultado = None

    with col_der:
        resultado = st.session_state.ultimo_resultado

        if resultado is None:
            st.markdown(
                "<div style='border:1px solid #1F2937; border-radius:3px; "
                "padding:3.5rem 2rem; color:#374151; font-size:0.88rem; "
                "line-height:1.6; text-align:center;'>"
                "<div style='font-size:1.8rem; margin-bottom:0.8rem; "
                "color:#1F2937;'>&#9634;</div>"
                "Ningún documento procesado aún.<br>"
                "<span style='font-size:0.8rem; color:#1F2937;'>"
                "Seleccione o cargue un archivo para iniciar el análisis.</span>"
                "</div>",
                unsafe_allow_html=True,
            )
        elif resultado.error:
            st.error(f"Error de procesamiento: {resultado.error}")
        else:
            ruta_val  = resultado.route or "—"
            conf_val  = resultado.validation.confidence if resultado.validation else 0.0
            ruta_color = "verde" if ruta_val == "load" else "ambar"
            ruta_texto = "CARGADO" if ruta_val == "load" else "EN REVISIÓN"

            # ── Tarjetas KPI ──
            k1, k2, k3 = st.columns(3)
            k1.metric("Tipo de documento",       resultado.document_type.value.capitalize())
            k2.metric("Decisión de enrutamiento", ruta_texto)
            k3.metric("Confianza de extracción",  f"{conf_val:.1%}")

            # Barra de confianza con etiqueta de color
            st.markdown(
                f"<div style='display:flex; align-items:center; gap:0.8rem; "
                f"margin:0.4rem 0 0.6rem 0;'>"
                f"{_badge(ruta_texto, ruta_color)}"
                f"<span style='font-size:0.75rem; color:#6B7280;'>"
                f"Confianza: {conf_val:.1%}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.progress(conf_val)
            st.divider()

            # ── Campos extraídos ──
            with st.expander("Campos extraídos", expanded=True):
                st.json(resultado.document.model_dump(mode="json", exclude={"meta"}))

            # ── Informe de validación ──
            with st.expander("Informe de validación"):
                if resultado.validation and resultado.validation.issues:
                    for inc in resultado.validation.issues:
                        sev = inc.severity.value if hasattr(inc.severity, "value") else str(inc.severity)
                        color_sev = "rojo" if sev == "error" else "ambar"
                        etiq_sev  = "ERROR" if sev == "error" else "AVISO"
                        st.markdown(
                            f"<div style='display:flex; gap:0.6rem; align-items:baseline; "
                            f"padding:0.4rem 0; border-bottom:1px solid #1F2937;'>"
                            f"{_badge(etiq_sev, color_sev)}"
                            f"<span style='color:#6B7280; font-size:0.78rem;'>"
                            f"[{inc.dimension}/{inc.field}]</span>"
                            f"<span style='font-size:0.85rem;'>{inc.message}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.markdown(
                        f"<div style='padding:0.5rem 0; font-size:0.85rem;'>"
                        f"{_badge('SIN INCIDENCIAS', 'verde')}"
                        f"&nbsp; El documento superó todas las reglas de validación."
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            # ── Detección de PII ──
            if resultado.pii and resultado.pii.findings:
                with st.expander("Detección de datos personales (PII)"):
                    import pandas as pd
                    st.dataframe(
                        pd.DataFrame([
                            {"Categoría de dato": k, "Ocurrencias": v}
                            for k, v in resultado.pii.findings.items()
                        ]),
                        use_container_width=True,
                        hide_index=True,
                    )

# ═════════════════════════════════════════════════════════════════════════════
# PESTAÑA 2 — CONSULTAS AL CORPUS
# ═════════════════════════════════════════════════════════════════════════════
with tab_consulta:
    st.markdown(
        "<p style='color:#6B7280; font-size:0.85rem; max-width:640px; "
        "line-height:1.6; margin-bottom:1.4rem;'>"
        "El agente enruta automáticamente cada consulta entre dos estrategias: "
        "<strong style='color:#9CA3AF;'>agregación estructurada</strong> "
        "(filtros, totales, conteos) y "
        "<strong style='color:#9CA3AF;'>búsqueda semántica</strong> "
        "sobre el corpus indexado.</p>",
        unsafe_allow_html=True,
    )

    consulta = st.text_input(
        "Consulta",
        value=st.session_state.texto_consulta,
        placeholder="Introduzca una pregunta en lenguaje natural sobre el corpus documental",
        key="input_consulta",
    )
    st.session_state.texto_consulta = consulta

    col_btn, col_void = st.columns([2, 8])
    with col_btn:
        ejecutar = st.button(
            "Ejecutar consulta",
            type="primary",
            disabled=not bool(consulta),
            use_container_width=True,
        )

    if ejecutar and consulta:
        with st.spinner("Procesando consulta..."):
            try:
                if conteos["cargados"] == 0:
                    _forzar_reindexado(pipeline)
                agente = pipeline.make_agent()
                st.session_state.ultima_respuesta = agente.ask(consulta)
            except Exception as exc:
                st.error(f"Error al procesar la consulta: {exc}")
                st.session_state.ultima_respuesta = None

    # ── Consultas de ejemplo ──
    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    _seccion("Consultas de ejemplo")
    for q in CONSULTAS_EJEMPLO:
        if st.button(
            f"→  {q}",
            key=f"ej_{q}",
            help="Haga clic para cargar esta consulta",
        ):
            st.session_state.texto_consulta = q
            st.rerun()

    # ── Resultado ──
    respuesta = st.session_state.ultima_respuesta
    if respuesta is not None:
        st.divider()
        estrategia      = "estructurada" if respuesta.route == "structured" else "semántica"
        badge_estrategia = _badge(
            "AGREGACIÓN ESTRUCTURADA" if respuesta.route == "structured" else "BÚSQUEDA SEMÁNTICA",
            "azul",
        )
        st.markdown(
            f"<div style='margin-bottom:0.6rem;'>{badge_estrategia}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='background:#111827; border:1px solid #1F2937; "
            f"border-left:3px solid #2563EB; border-radius:3px; "
            f"padding:1.1rem 1.4rem; font-size:0.93rem; line-height:1.65;'>"
            f"{respuesta.answer}</div>",
            unsafe_allow_html=True,
        )
        if respuesta.evidence:
            with st.expander("Referencias y evidencia"):
                for ref in respuesta.evidence:
                    st.markdown(
                        f"<div style='padding:0.25rem 0; font-size:0.82rem; "
                        f"color:#6B7280; border-bottom:1px solid #111827;'>"
                        f"<span style='color:#374151;'>→</span>&nbsp;"
                        f"<code style='font-size:0.8rem; color:#93C5FD;'>{ref}</code>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

# ═════════════════════════════════════════════════════════════════════════════
# PESTAÑA 3 — PANEL DE OPERACIONES
# ═════════════════════════════════════════════════════════════════════════════
with tab_ops:
    conteos = _wh_conteos()  # refrescar en cada render

    if conteos["cargados"] == 0 and conteos["revision"] == 0:
        st.markdown(
            "<div style='border:1px solid #1F2937; border-radius:3px; "
            "padding:2.5rem 2rem; color:#4B5563; font-size:0.88rem; "
            "line-height:1.7; max-width:520px;'>"
            "<strong style='color:#6B7280;'>El almacén no contiene documentos procesados.</strong><br>"
            "Ejecute el pipeline sobre el corpus de muestra para poblar "
            "el warehouse y habilitar las métricas operacionales."
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
        if st.button("Procesar corpus de muestra", type="primary"):
            with st.spinner("Procesando documentos..."):
                try:
                    n = _forzar_reindexado(pipeline)
                    st.success(f"{n} documentos procesados e indexados correctamente.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error durante el procesamiento: {exc}")
    else:
        total        = conteos["cargados"] + conteos["revision"]
        tasa_carga   = conteos["cargados"] / total if total else 0

        # ── Indicadores KPI ──
        _seccion("Indicadores clave")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Documentos procesados",        total)
        k2.metric(
            "Tasa de carga al warehouse",
            f"{tasa_carga:.1%}",
            delta=f"{conteos['cargados']} cargados",
        )
        k3.metric(
            "Pendientes de revisión humana",
            conteos["revision"],
            delta_color="inverse",
        )
        k4.metric(
            "Confianza media de extracción",
            f"{conteos['conf_media']:.1%}" if conteos["conf_media"] else "—",
        )

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        col_graf, col_cola = st.columns(2, gap="large")

        with col_graf:
            _seccion("Distribución por tipo de documento")
            if conteos["por_tipo"]:
                import pandas as pd
                df_graf = pd.DataFrame.from_dict(
                    conteos["por_tipo"], orient="index", columns=["Documentos"]
                )
                df_graf.index.name = "Tipo"
                st.bar_chart(df_graf, use_container_width=True, height=240)
            else:
                st.markdown(
                    "<p style='color:#4B5563; font-size:0.85rem;'>"
                    "Sin datos disponibles.</p>",
                    unsafe_allow_html=True,
                )

        with col_cola:
            _seccion("Cola de revisión humana")
            filas_revision = _wh_cola_revision()
            if filas_revision:
                import pandas as pd
                st.dataframe(
                    pd.DataFrame(filas_revision),
                    use_container_width=True,
                    hide_index=True,
                    height=260,
                )
            else:
                st.markdown(
                    f"<div style='padding:0.6rem 0; font-size:0.85rem;'>"
                    f"{_badge('COLA VACÍA', 'verde')}"
                    f"&nbsp; No existen documentos pendientes de revisión humana."
                    f"</div>",
                    unsafe_allow_html=True,
                )

# ═════════════════════════════════════════════════════════════════════════════
# PESTAÑA 4 — AGENTES CREWAI
# ═════════════════════════════════════════════════════════════════════════════
with tab_agentes:
    try:
        from app.agentes_page import show_agentes_page
        show_agentes_page()
    except ImportError:
        from agentes_page import show_agentes_page
        show_agentes_page()

# ═════════════════════════════════════════════════════════════════════════════
# PESTAÑA 5 — DASHBOARD DE TENDENCIAS
# ═════════════════════════════════════════════════════════════════════════════
with tab_dashboard:
    try:
        from app.dashboard_page import show_dashboard_page
        show_dashboard_page()
    except ImportError:
        from dashboard_page import show_dashboard_page
        show_dashboard_page()
