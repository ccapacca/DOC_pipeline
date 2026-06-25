"""
Página profesional de Agentes CrewAI.
Interfaz moderna con cards, indicadores visuales y resultados estructurados.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st


def show_agentes_page() -> None:
    """Interfaz profesional para análisis con agentes CrewAI."""

    # ── Estilos personalizados ────────────────────────────────────────────────
    st.markdown(
        """
        <style>
        .agente-card {
            padding: 1.1rem 1.2rem;
            border-radius: 8px;
            color: white;
            margin: 0.4rem 0;
            box-shadow: 0 4px 12px rgba(0,0,0,0.25);
            min-height: 150px;
        }
        .agente-card h3 {
            margin: 0 0 0.4rem 0;
            font-size: 1rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        .agente-card p {
            font-size: 0.82rem;
            line-height: 1.4;
            margin: 0;
            opacity: 0.95;
        }
        .agente-card.extractor {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        }
        .agente-card.analyzer {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        }
        .agente-card.insights {
            background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        }
        .step-pill {
            display: inline-block;
            background: #1F2937;
            color: #9CA3AF;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.4rem;
        }
        .step-pill.active {
            background: #2563EB;
            color: white;
        }
        .step-pill.done {
            background: #059669;
            color: white;
        }
        .metric-tile {
            background: #0D1526;
            border: 1px solid #1F2937;
            border-radius: 6px;
            padding: 0.9rem 1rem;
            text-align: center;
        }
        .metric-tile .label {
            font-size: 0.68rem;
            color: #6B7280;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.3rem;
        }
        .metric-tile .value {
            font-size: 1.4rem;
            font-weight: 600;
            color: #F9FAFB;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown(
        "<div style='margin-bottom:0.2rem;'>"
        "<span style='font-size:1.55rem; font-weight:300; letter-spacing:-0.02em; "
        "color:#F9FAFB;'>Análisis Inteligente con Agentes CrewAI</span>"
        "</div>"
        "<div style='font-size:0.82rem; color:#6B7280; letter-spacing:0.03em; "
        "margin-bottom:1.2rem;'>"
        "Pipeline secuencial de 3 agentes agenticos · Groq llama-3.3-70b · ChromaDB"
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Cards de los 3 agentes ────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """<div class="agente-card extractor">
            <h3>📥 Agente 1 · Extractor</h3>
            <p>Lee boletas PDF o texto. Extrae medicamentos, cantidades,
            precios unitarios, subtotales y datos del cliente.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """<div class="agente-card analyzer">
            <h3>📊 Agente 2 · Analizador</h3>
            <p>Top ventas, alertas de stock bajo, márgenes promedio
            e ingresos por categoría terapéutica.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """<div class="agente-card insights">
            <h3>💡 Agente 3 · Estratega</h3>
            <p>Bundling, cross-sell, reabastecimiento urgente
            y ajustes de precio priorizados por impacto económico.</p>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    st.divider()

    # ── Entrada ───────────────────────────────────────────────────────────────
    st.markdown("### 📋 Entrada")

    entrada_tab1, entrada_tab2, entrada_tab3 = st.tabs([
        "📝 Pegar texto",
        "📤 Subir PDF",
        "🎯 Demo automático",
    ])

    texto_a_analizar: str | None = None

    with entrada_tab1:
        texto_input = st.text_area(
            "Contenido de boleta",
            height=220,
            placeholder=(
                "FARMACIA DEVIOZ\n"
                "Boleta: DV-20260617-ABC123\n"
                "Cliente: Juan Pérez\n"
                "Amoxicilina 500mg  3  S/ 18.50  S/ 55.50\n"
                "Omeprazol 20mg     2  S/ 3.00   S/ 6.00\n"
                "Total: S/ 72.54"
            ),
            label_visibility="collapsed",
        )
        if st.button("▶️ Analizar texto", type="primary",
                     key="btn_texto", use_container_width=True):
            if texto_input.strip():
                texto_a_analizar = texto_input
            else:
                st.warning("⚠️ Pega el contenido de una boleta primero.")

    with entrada_tab2:
        archivo = st.file_uploader(
            "Sube un PDF de boleta DEVIOZ",
            type=["pdf"],
            label_visibility="collapsed",
        )
        if archivo and st.button("▶️ Extraer y analizar PDF",
                                  type="primary", key="btn_pdf",
                                  use_container_width=True):
            texto_a_analizar = _extraer_texto_pdf(archivo)

    with entrada_tab3:
        demo_text = """FARMACIA DEVIOZ
RUC: 20123456789 | Av. Principal 123, Lima, Perú
BOLETA ELECTRÓNICA DE VENTA
N° Boleta DV-20260617-DEMO01
Fecha de emisión 17/06/2026
Cliente: María García

DETALLE DE PRODUCTOS
Medicamento / Producto         Cant.  P. Unitario  Subtotal
Azitromicina 500mg              3      S/ 35.00     S/ 105.00
Omeprazol 20mg                  2      S/ 3.00      S/ 6.00
Loratadina 10mg                 2      S/ 8.00      S/ 16.00

Subtotal (sin IGV)  S/ 109.32
IGV (18%)           S/ 19.68
TOTAL PAGADO        S/ 129.00"""

        st.code(demo_text, language="text")
        if st.button("▶️ Ejecutar demo", type="primary",
                     key="btn_demo", use_container_width=True):
            texto_a_analizar = demo_text

    # ── Procesamiento ─────────────────────────────────────────────────────────
    if texto_a_analizar:
        st.divider()
        _ejecutar_pipeline(texto_a_analizar)

    # ── Histórico persistente ─────────────────────────────────────────────────
    st.divider()
    _render_historico()

    # ── Si se seleccionó un análisis del histórico, mostrarlo ────────────────
    if st.session_state.get("analisis_id"):
        from src.database import obtener_analisis
        prev = obtener_analisis(st.session_state["analisis_id"])
        if prev:
            st.divider()
            st.markdown(
                f"### 🔄 Análisis previo · #{prev['id']}  \n"
                f"<span style='color:#6B7280;font-size:0.85rem'>"
                f"Cliente: <b>{prev['cliente']}</b> · Fecha: {prev['fecha']} · "
                f"Boleta: {prev['numero_boleta']}</span>",
                unsafe_allow_html=True,
            )
            if st.button("✖ Cerrar análisis previo", key="btn_cerrar_prev"):
                del st.session_state["analisis_id"]
                st.rerun()
            _render_resultados(prev["resultado"])

    # ── Ayuda ─────────────────────────────────────────────────────────────────
    st.divider()
    with st.expander("ℹ️ ¿Cómo funciona este pipeline?"):
        st.markdown(
            """
**Flujo secuencial de 3 agentes:**

1. **Extractor** → Lee la boleta y devuelve JSON con medicamentos,
   cantidades, precios, cliente y totales.
2. **Analizador** → Toma la salida del Extractor + contexto del inventario
   (categorías terapéuticas) y produce un resumen ejecutivo.
3. **Estratega** → Toma el análisis + búsqueda vectorial en ChromaDB
   y genera recomendaciones priorizadas por impacto económico.

**Stack técnico:**
- CrewAI 1.14.7 — framework de agentes
- Groq API (`llama-3.3-70b-versatile`) — LLM de baja latencia
- ChromaDB — búsqueda vectorial con `all-MiniLM-L6-v2`
- LangChain — integración LLM
            """
        )


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def _extraer_texto_pdf(archivo) -> str | None:
    """Extrae texto de un PDF subido por el usuario."""
    try:
        import pdfplumber
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(archivo.read())
            tmp_path = tmp.name
        texto = ""
        with pdfplumber.open(tmp_path) as pdf:
            for page in pdf.pages:
                texto += (page.extract_text() or "") + "\n"
        Path(tmp_path).unlink(missing_ok=True)
        if texto.strip():
            return texto
        st.error("❌ No se pudo extraer texto del PDF.")
    except Exception as e:
        st.error(f"❌ Error al leer PDF: {e}")
    return None


def _ejecutar_pipeline(texto: str) -> None:
    """Ejecuta los 3 agentes con streaming en vivo y persiste el resultado."""
    st.markdown("### ⏳ Procesando")
    estado_col1, estado_col2, estado_col3 = st.columns(3)
    placeholders = {
        "Extractor":  estado_col1.empty(),
        "Analizador": estado_col2.empty(),
        "Estratega":  estado_col3.empty(),
    }
    iconos = {"Extractor": "📥", "Analizador": "📊", "Estratega": "💡"}

    def _pill(estado: str, nombre: str) -> str:
        label = f"{iconos[nombre]} {nombre}"
        if estado == "inicio":
            return f"<span class='step-pill active'>● {label} — Procesando</span>"
        if estado == "completado":
            return f"<span class='step-pill done'>✓ {label} — Listo</span>"
        return f"<span class='step-pill'>○ {label} — En espera</span>"

    for nombre, ph in placeholders.items():
        ph.markdown(_pill("espera", nombre), unsafe_allow_html=True)

    progress = st.progress(0, text="Iniciando pipeline...")

    # ── Stream en vivo ───────────────────────────────────────────────────────
    st.markdown("#### 🔴 Razonamiento en vivo")
    stream_box = st.container()
    log_state: dict = {"lines": []}

    def stream_callback(agente: str, evento: str, contenido: str) -> None:
        ph = placeholders.get(agente)
        if ph is not None:
            ph.markdown(_pill(evento, agente), unsafe_allow_html=True)
        avance = {"Extractor": 25, "Analizador": 60, "Estratega": 90}
        if evento == "inicio":
            progress.progress(avance.get(agente, 10), text=f"{agente} iniciando...")
        if contenido:
            prefix = {"inicio": "▶", "pensando": "›", "completado": "✓"}.get(evento, "·")
            line = f"**{iconos.get(agente,'•')} {agente}** {prefix} {contenido}"
            log_state["lines"].append(line)
            with stream_box:
                st.markdown(
                    "<div style='background:#0D1526;border:1px solid #1F2937;"
                    "border-radius:6px;padding:0.9rem 1rem;max-height:280px;"
                    "overflow-y:auto;font-size:0.82rem;line-height:1.5;'>"
                    + "<br>".join(log_state["lines"][-40:])
                    + "</div>",
                    unsafe_allow_html=True,
                )

    # ── Ejecución ────────────────────────────────────────────────────────────
    try:
        from src.agents.crew_manager import CrewManager
        from src.database import guardar_analisis

        progress.progress(10, text="Cargando agentes...")
        manager = CrewManager()

        resultado = manager.procesar_boleta_con_streaming(
            texto, callback=stream_callback
        )
        progress.progress(100, text="Pipeline completado")

        # Persistir en SQLite
        ext = resultado.get("extraccion", {}) or {}
        try:
            id_guardado = guardar_analisis(
                cliente       = ext.get("cliente") or "Sin nombre",
                numero_boleta = ext.get("numero_boleta") or "N/A",
                total_boleta  = float(ext.get("total") or 0),
                medicamentos  = ext.get("medicamentos") or [],
                resultado_json= resultado,
                extraccion    = ext,
                analisis      = resultado.get("analisis", {}),
                insights      = resultado.get("insights", {}),
                notas         = "Análisis vía Streamlit",
            )
            st.success(f"✅ Análisis completado y guardado en histórico (#{id_guardado})")
        except Exception as db_exc:
            st.success("✅ Análisis completado")
            st.warning(f"⚠️ No se pudo guardar en histórico: {db_exc}")

        st.markdown("### 📊 Resultados")
        _render_resultados(resultado)

    except Exception as exc:
        progress.empty()
        st.error(f"❌ Error en el pipeline: {exc}")
        with st.expander("Ver traza del error"):
            st.exception(exc)


def _render_historico() -> None:
    """Renderiza la sección de histórico persistente."""
    from src.database import listar_analisis, eliminar_analisis, contar_analisis

    total = contar_analisis()
    st.markdown(
        f"### 📜 Histórico de Análisis "
        f"<span style='color:#6B7280;font-size:0.85rem'>"
        f"· {total} análisis guardados</span>",
        unsafe_allow_html=True,
    )

    tab_recientes, tab_buscar = st.tabs(["📋 Últimos análisis", "🔍 Buscar"])

    with tab_recientes:
        items = listar_analisis(limite=20)
        if not items:
            st.info("Sin análisis previos. Ejecuta uno arriba para crear el primero.")
        else:
            _render_lista_analisis(items)

    with tab_buscar:
        q = st.text_input("Buscar por cliente:",
                          placeholder="ej. María García",
                          label_visibility="collapsed")
        if q:
            resultados = listar_analisis(limite=50, cliente=q)
            if resultados:
                st.caption(f"{len(resultados)} resultado(s) para '{q}'")
                _render_lista_analisis(resultados)
            else:
                st.warning(f"Sin resultados para '{q}'.")


def _render_lista_analisis(items: list[dict]) -> None:
    """Tabla compacta con acciones por fila."""
    # Cabecera
    h = st.columns([0.6, 2, 2, 2, 1.2, 1, 1.2])
    for col, label in zip(h, ["ID", "Cliente", "Boleta", "Fecha",
                              "Total", "Meds", ""]):
        col.markdown(
            f"<div style='color:#6B7280;font-size:0.7rem;text-transform:uppercase;"
            f"letter-spacing:0.08em;font-weight:600;'>{label}</div>",
            unsafe_allow_html=True,
        )

    from src.database import eliminar_analisis

    for a in items:
        c = st.columns([0.6, 2, 2, 2, 1.2, 1, 1.2])
        c[0].markdown(f"`#{a['id']}`")
        c[1].markdown(f"**{a['cliente'] or '—'}**")
        c[2].markdown(f"{a['numero_boleta'] or '—'}")
        c[3].caption(str(a['fecha'])[:16])
        c[4].markdown(f"S/ {a['total']:.2f}")
        c[5].markdown(f"{a['medicamentos']}")
        with c[6]:
            sub = st.columns(2)
            if sub[0].button("Ver", key=f"ver_{a['id']}", use_container_width=True):
                st.session_state["analisis_id"] = a["id"]
                st.rerun()
            if sub[1].button("🗑", key=f"del_{a['id']}", use_container_width=True):
                eliminar_analisis(a["id"])
                if st.session_state.get("analisis_id") == a["id"]:
                    del st.session_state["analisis_id"]
                st.rerun()


def _render_resultados(resultado: dict) -> None:
    """Renderiza los resultados de los 3 agentes con métricas visuales."""
    ext = resultado.get("extraccion", {})
    analisis = resultado.get("analisis", {})
    insights = resultado.get("insights", {})

    # ── Métricas rápidas ──────────────────────────────────────────────────────
    meds = ext.get("medicamentos", []) if isinstance(ext, dict) else []
    total_ing = analisis.get("total_ingresos_analizados", 0) if isinstance(analisis, dict) else 0
    n_prioridad = len(insights.get("prioridad_alta", [])) if isinstance(insights, dict) else 0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"<div class='metric-tile'><div class='label'>Medicamentos</div>"
            f"<div class='value'>{len(meds)}</div></div>",
            unsafe_allow_html=True,
        )
    with m2:
        total_boleta = ext.get("total", "—") if isinstance(ext, dict) else "—"
        st.markdown(
            f"<div class='metric-tile'><div class='label'>Total boleta</div>"
            f"<div class='value'>S/ {total_boleta}</div></div>",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"<div class='metric-tile'><div class='label'>Ingresos analizados</div>"
            f"<div class='value'>S/ {total_ing}</div></div>",
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"<div class='metric-tile'><div class='label'>Acciones urgentes</div>"
            f"<div class='value'>{n_prioridad}</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ── Tabs de resultados detallados ─────────────────────────────────────────
    r1, r2, r3, r4 = st.tabs([
        "📥 Extracción",
        "📊 Análisis",
        "💡 Recomendaciones",
        "📋 JSON completo",
    ])

    with r1:
        cliente = ext.get("cliente", "—") if isinstance(ext, dict) else "—"
        fecha = ext.get("fecha", "—") if isinstance(ext, dict) else "—"
        numero = ext.get("numero_boleta", "—") if isinstance(ext, dict) else "—"

        c1, c2, c3 = st.columns(3)
        c1.metric("Cliente", cliente)
        c2.metric("Fecha", fecha)
        c3.metric("N° Boleta", numero)

        if meds:
            st.markdown("**Medicamentos extraídos:**")
            st.dataframe(meds, use_container_width=True, hide_index=True)
        st.json(ext, expanded=False)

    with r2:
        if isinstance(analisis, dict):
            tops = analisis.get("top_medicamentos", [])
            if tops:
                st.markdown("**🏆 Top medicamentos por ingresos:**")
                for i, t in enumerate(tops, 1):
                    st.markdown(
                        f"**{i}. {t.get('nombre', '?')}** — "
                        f"{t.get('unidades_vendidas', '?')} uds · "
                        f"S/ {t.get('ingresos', '?')} "
                        f"<span style='color:#6B7280;font-size:0.8rem'>"
                        f"({t.get('categoria', '—')})</span>",
                        unsafe_allow_html=True,
                    )

            alertas = analisis.get("alertas_stock_bajo", [])
            if alertas:
                st.markdown("**⚠️ Alertas de stock bajo:**")
                for a in alertas:
                    st.warning(
                        f"**{a.get('nombre', '?')}** — "
                        f"stock {a.get('stock_actual', '?')} uds "
                        f"(umbral {a.get('umbral_critico', 50)})"
                    )

            obs = analisis.get("observaciones", [])
            if obs:
                st.markdown("**📝 Observaciones:**")
                for o in obs:
                    st.markdown(f"- {o}")
        st.json(analisis, expanded=False)

    with r3:
        if isinstance(insights, dict):
            prioridad = insights.get("prioridad_alta", [])
            if prioridad:
                st.markdown("**🔴 Acciones urgentes:**")
                for p in prioridad:
                    st.error(
                        f"**{p.get('tipo', 'ACCION')}** — {p.get('accion', '—')}  \n"
                        f"*Razón:* {p.get('razon', '—')}  \n"
                        f"*Impacto:* {p.get('impacto_estimado', '—')}"
                    )

            bundles = insights.get("oportunidades_bundling", [])
            if bundles:
                st.markdown("**🎁 Oportunidades de bundling:**")
                for b in bundles:
                    combo = " + ".join(b.get("combo", []))
                    st.info(
                        f"**Combo:** {combo}  \n"
                        f"*Razón:* {b.get('razon', '—')}  \n"
                        f"*Precio sugerido:* {b.get('precio_sugerido_combo', '—')} "
                        f"(ahorro {b.get('ahorro_cliente', '—')})"
                    )

            cross = insights.get("cross_selling", [])
            if cross:
                st.markdown("**🔁 Cross-selling:**")
                for c in cross:
                    st.markdown(
                        f"- **{c.get('producto_principal', '?')}** → "
                        f"sugerir **{c.get('sugerencia', '?')}**  \n"
                        f"  💬 *Script:* \"{c.get('script_vendedor', '—')}\""
                    )

            precios = insights.get("alertas_precio", [])
            if precios:
                st.markdown("**💰 Alertas de precio:**")
                for p in precios:
                    st.markdown(
                        f"- **{p.get('medicamento', '?')}**: "
                        f"{p.get('precio_actual', '?')} → "
                        f"**{p.get('precio_sugerido', '?')}** "
                        f"({p.get('justificacion', '—')})"
                    )

            resumen = insights.get("resumen_ejecutivo")
            if resumen:
                st.markdown("**📌 Resumen ejecutivo:**")
                st.info(resumen)
        st.json(insights, expanded=False)

    with r4:
        st.markdown("**JSON completo del pipeline:**")
        st.json(resultado, expanded=True)

        st.download_button(
            label="⬇️ Descargar JSON",
            data=json.dumps(resultado, indent=2, ensure_ascii=False),
            file_name="analisis_agentes.json",
            mime="application/json",
            use_container_width=True,
        )
