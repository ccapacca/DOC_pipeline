"""
Dashboard de tendencias: gráficos interactivos + KPIs agregados.
Convierte los análisis individuales del histórico en business intelligence.
"""
from __future__ import annotations

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.analytics import (
    agregar_medicamentos_vendidos,
    ingresos_por_categoria,
    analisis_temporal,
    clientes_recurrentes,
    comparar_periodos,
    productos_que_crecen,
    kpis_generales,
    obtener_periodo,
)

# Tema oscuro coherente con el resto de la plataforma
_PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(13,21,38,0.6)",
    font=dict(color="#E5E7EB", size=12),
    margin=dict(l=20, r=20, t=50, b=20),
)


def _sync_mysql_quietly() -> int:
    """Sync MySQL → SQLite en background; ignora errores silenciosamente."""
    try:
        from src.mysql_bridge import sync_mysql_to_sqlite
        return sync_mysql_to_sqlite()
    except Exception:
        return 0


def show_dashboard_page() -> None:
    """Dashboard de tendencias del histórico completo."""

    # FIX 7: sync MySQL → SQLite antes de renderizar
    synced = _sync_mysql_quietly()

    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown(
        "<div style='margin-bottom:0.2rem;'>"
        "<span style='font-size:1.55rem; font-weight:300; letter-spacing:-0.02em; "
        "color:#F9FAFB;'>Dashboard de Tendencias</span>"
        "</div>"
        "<div style='font-size:0.82rem; color:#6B7280; letter-spacing:0.03em; "
        "margin-bottom:1.2rem;'>"
        "Inteligencia de negocio agregada del histórico de análisis"
        "</div>",
        unsafe_allow_html=True,
    )

    if synced > 0:
        st.success(f"✅ {synced} análisis nuevos sincronizados desde Farmaciadevoz (MySQL)")

    # ── Selector de período ──────────────────────────────────────────────────
    p1, p2, p3 = st.columns([1, 2, 2])
    with p1:
        dias = st.selectbox(
            "Período",
            [7, 14, 30, 60, 90],
            index=2,
            format_func=lambda x: f"Últimos {x} días",
            key="dashboard_dias",
        )
    inicio, fin = obtener_periodo(dias)
    p2.caption(f"📅 Desde: **{inicio.strftime('%d/%m/%Y')}**")
    p3.caption(f"📅 Hasta: **{fin.strftime('%d/%m/%Y')}**")

    st.divider()

    # ── KPIs globales + comparación período ───────────────────────────────────
    st.markdown("### 📈 KPIs")
    kpis = kpis_generales()
    comp = comparar_periodos(dias)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "Análisis (período)",
            comp["actual"]["analisis"],
            delta=f"{comp['delta_analisis_pct']:+.1f}% vs anterior",
        )
    with k2:
        st.metric(
            "Ingresos (período)",
            f"S/ {comp['actual']['ingresos']:.2f}",
            delta=f"{comp['delta_ingresos_pct']:+.1f}% vs anterior",
        )
    with k3:
        st.metric(
            "Ticket promedio",
            f"S/ {comp['actual']['ticket']:.2f}",
            delta=f"{comp['delta_ticket_pct']:+.1f}% vs anterior",
        )
    with k4:
        st.metric(
            "Clientes únicos (global)",
            kpis["clientes_unicos"],
            delta=f"{kpis['total_analisis']} análisis totales",
        )

    # KPIs secundarios
    k5, k6 = st.columns(2)
    k5.markdown(
        f"<div style='background:#0D1526;border:1px solid #1F2937;border-radius:6px;"
        f"padding:0.9rem 1rem;'>"
        f"<div style='color:#6B7280;font-size:0.7rem;text-transform:uppercase;"
        f"letter-spacing:0.08em;'>Ingresos globales (todo el histórico)</div>"
        f"<div style='font-size:1.4rem;color:#F9FAFB;font-weight:600;'>"
        f"S/ {kpis['ingresos_totales']:.2f}</div></div>",
        unsafe_allow_html=True,
    )
    k6.markdown(
        f"<div style='background:#0D1526;border:1px solid #1F2937;border-radius:6px;"
        f"padding:0.9rem 1rem;'>"
        f"<div style='color:#6B7280;font-size:0.7rem;text-transform:uppercase;"
        f"letter-spacing:0.08em;'>Medicamentos vendidos (acumulado)</div>"
        f"<div style='font-size:1.4rem;color:#F9FAFB;font-weight:600;'>"
        f"{kpis['medicamentos_vendidos_total']}</div></div>",
        unsafe_allow_html=True,
    )

    st.divider()

    # ── Gráficos ─────────────────────────────────────────────────────────────
    tab_tops, tab_cats, tab_temp, tab_clientes, tab_crecen = st.tabs([
        "🏆 Top productos",
        "🧪 Categorías",
        "📈 Evolución temporal",
        "👥 Clientes recurrentes",
        "🚀 Productos que crecen",
    ])

    # ── Tops ─────────────────────────────────────────────────────────────────
    with tab_tops:
        tops = agregar_medicamentos_vendidos(inicio, fin, limite=15)
        if tops:
            fig = px.bar(
                tops,
                x="ingresos",
                y="nombre",
                orientation="h",
                color="cantidad",
                color_continuous_scale="Viridis",
                labels={"ingresos": "Ingresos (S/)", "nombre": "",
                        "cantidad": "Unidades"},
                title=f"Top 15 medicamentos por ingresos — últimos {dias} días",
            )
            fig.update_layout(
                **_PLOTLY_LAYOUT,
                height=500,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("📋 Tabla completa"):
                st.dataframe(
                    tops, use_container_width=True, hide_index=True,
                    column_config={
                        "cantidad": st.column_config.NumberColumn(format="%.0f"),
                        "ingresos": st.column_config.NumberColumn(format="S/ %.2f"),
                    },
                )
        else:
            st.info("Sin datos en este período. Ejecuta análisis primero.")

    # ── Categorías ───────────────────────────────────────────────────────────
    with tab_cats:
        cat = ingresos_por_categoria(inicio, fin)
        if cat:
            fig = go.Figure(data=[go.Pie(
                labels=list(cat.keys()),
                values=list(cat.values()),
                hole=0.45,
                hovertemplate="<b>%{label}</b><br>S/ %{value:.2f} "
                              "(%{percent})<extra></extra>",
                marker=dict(line=dict(color="#0D1526", width=2)),
            )])
            fig.update_layout(
                **_PLOTLY_LAYOUT,
                title=f"Ingresos por categoría terapéutica — últimos {dias} días",
                height=450,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Sin datos de categorías en este período.")

    # ── Temporal ─────────────────────────────────────────────────────────────
    with tab_temp:
        temporal = analisis_temporal(inicio, fin)
        if temporal:
            fechas = list(temporal.keys())
            valores = list(temporal.values())
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fechas, y=valores,
                mode="lines+markers",
                fill="tozeroy",
                line=dict(color="#4facfe", width=2.5),
                marker=dict(size=7, color="#00f2fe"),
                fillcolor="rgba(79, 172, 254, 0.15)",
                hovertemplate="<b>%{x}</b><br>S/ %{y:.2f}<extra></extra>",
            ))
            fig.update_layout(
                **_PLOTLY_LAYOUT,
                title=f"Evolución de ingresos diarios — últimos {dias} días",
                height=420,
                xaxis_title="Fecha",
                yaxis_title="Ingresos (S/)",
                hovermode="x unified",
            )
            st.plotly_chart(fig, use_container_width=True)

            total_p = sum(valores)
            promedio_p = total_p / len(valores) if valores else 0
            c1, c2, c3 = st.columns(3)
            c1.metric("Total del período", f"S/ {total_p:.2f}")
            c2.metric("Promedio diario", f"S/ {promedio_p:.2f}")
            c3.metric("Días con ventas", f"{len(valores)} días")
        else:
            st.info("Sin datos temporales en este período.")

    # ── Clientes ─────────────────────────────────────────────────────────────
    with tab_clientes:
        clientes = clientes_recurrentes(limite=15)
        if clientes:
            fig = px.bar(
                clientes,
                x="compras", y="cliente",
                orientation="h",
                color="ingresos",
                color_continuous_scale="Greens",
                labels={"compras": "Número de compras", "cliente": "",
                        "ingresos": "Ingresos (S/)"},
                title="Top 15 clientes por frecuencia de compra",
            )
            fig.update_layout(
                **_PLOTLY_LAYOUT,
                height=500,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("📋 Tabla de clientes"):
                st.dataframe(
                    clientes, use_container_width=True, hide_index=True,
                    column_config={
                        "compras": st.column_config.NumberColumn(format="%d"),
                        "ingresos": st.column_config.NumberColumn(format="S/ %.2f"),
                    },
                )
        else:
            st.info("Sin clientes recurrentes en el histórico aún.")

    # ── Productos que crecen ─────────────────────────────────────────────────
    with tab_crecen:
        crecen = productos_que_crecen(dias=dias, top=10)
        crecen_pos = [p for p in crecen if p["delta_abs"] > 0]
        if crecen_pos:
            fig = px.bar(
                crecen_pos,
                x="delta_abs", y="nombre",
                orientation="h",
                color="delta_pct",
                color_continuous_scale="RdYlGn",
                labels={"delta_abs": "Crecimiento S/", "nombre": "",
                        "delta_pct": "% vs anterior"},
                title=f"Top productos que más crecen — período actual vs anterior "
                      f"({dias}d)",
            )
            fig.update_layout(
                **_PLOTLY_LAYOUT,
                height=500,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("📋 Detalle de crecimiento"):
                st.dataframe(
                    crecen, use_container_width=True, hide_index=True,
                    column_config={
                        "ingresos_actual": st.column_config.NumberColumn(format="S/ %.2f"),
                        "ingresos_previo": st.column_config.NumberColumn(format="S/ %.2f"),
                        "delta_abs":       st.column_config.NumberColumn(format="S/ %.2f"),
                        "delta_pct":       st.column_config.NumberColumn(format="%.1f%%"),
                    },
                )
        else:
            st.info(
                "Sin datos comparables todavía. "
                "Necesitas al menos 2 períodos de análisis para ver crecimiento."
            )
