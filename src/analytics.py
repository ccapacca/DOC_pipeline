"""
Módulo de analytics: agrega datos del histórico (SQLite) para insights
a nivel farmacia: tops, categorías, evolución, clientes y KPIs.
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta

from src.database import DB_PATH, init_db


def _conn() -> sqlite3.Connection:
    init_db()
    return sqlite3.connect(DB_PATH)


def obtener_periodo(dias: int = 30) -> tuple[datetime, datetime]:
    fin = datetime.now()
    inicio = fin - timedelta(days=dias)
    return inicio, fin


def agregar_medicamentos_vendidos(
    inicio: datetime | None = None,
    fin: datetime | None = None,
    limite: int = 10,
) -> list[dict]:
    """Top medicamentos por ingresos en el período."""
    if not inicio or not fin:
        inicio, fin = obtener_periodo(30)

    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT extraccion_json
            FROM analisis
            WHERE fecha_analisis BETWEEN ? AND ?
            """,
            (inicio.isoformat(), fin.isoformat()),
        ).fetchall()

    agg: dict[str, dict] = defaultdict(lambda: {"cantidad": 0.0, "ingresos": 0.0})
    for (ext_json,) in rows:
        if not ext_json:
            continue
        try:
            ext = json.loads(ext_json)
        except Exception:
            continue
        if not isinstance(ext, dict):
            continue
        for med in ext.get("medicamentos", []) or []:
            try:
                nombre = (med.get("nombre") or "?").strip()
                cant = float(med.get("cantidad") or 0)
                precio = float(med.get("precio_unitario") or 0)
                subtotal = med.get("subtotal")
                ingreso = float(subtotal) if subtotal is not None else cant * precio
                agg[nombre]["cantidad"] += cant
                agg[nombre]["ingresos"] += ingreso
            except Exception:
                pass

    tops = sorted(
        [{"nombre": k, "cantidad": v["cantidad"], "ingresos": v["ingresos"]}
         for k, v in agg.items()],
        key=lambda x: x["ingresos"],
        reverse=True,
    )
    return tops[:limite]


def ingresos_por_categoria(
    inicio: datetime | None = None,
    fin: datetime | None = None,
) -> dict[str, float]:
    """Ingresos por categoría terapéutica (desde el output del Analizador)."""
    if not inicio or not fin:
        inicio, fin = obtener_periodo(30)

    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT analisis_json
            FROM analisis
            WHERE fecha_analisis BETWEEN ? AND ?
            """,
            (inicio.isoformat(), fin.isoformat()),
        ).fetchall()

    cat_agg: dict[str, float] = defaultdict(float)
    for (analisis_json,) in rows:
        if not analisis_json:
            continue
        try:
            an = json.loads(analisis_json)
        except Exception:
            continue
        if not isinstance(an, dict):
            continue

        # Opción A: ingresos_por_categoria como dict {cat: {ingresos, unidades}}
        ipc = an.get("ingresos_por_categoria")
        if isinstance(ipc, dict):
            for cat, val in ipc.items():
                if isinstance(val, dict):
                    cat_agg[cat] += float(val.get("ingresos") or 0)
                else:
                    try:
                        cat_agg[cat] += float(val or 0)
                    except Exception:
                        pass

        # Opción B: agregando desde top_medicamentos
        for top in an.get("top_medicamentos", []) or []:
            cat = top.get("categoria") or "Otros"
            try:
                cat_agg[cat] += float(top.get("ingresos") or 0)
            except Exception:
                pass

    return {k: v for k, v in cat_agg.items() if v > 0}


def analisis_temporal(
    inicio: datetime | None = None,
    fin: datetime | None = None,
) -> dict[str, float]:
    """Ingresos por día en el período."""
    if not inicio or not fin:
        inicio, fin = obtener_periodo(30)

    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT fecha_analisis, total_boleta
            FROM analisis
            WHERE fecha_analisis BETWEEN ? AND ?
            ORDER BY fecha_analisis ASC
            """,
            (inicio.isoformat(), fin.isoformat()),
        ).fetchall()

    temporal: dict[str, float] = defaultdict(float)
    for fecha_str, total in rows:
        if not fecha_str:
            continue
        try:
            fecha = datetime.fromisoformat(str(fecha_str).replace(" ", "T")).date()
        except Exception:
            try:
                fecha = datetime.strptime(str(fecha_str)[:10], "%Y-%m-%d").date()
            except Exception:
                continue
        temporal[str(fecha)] += float(total or 0)

    return dict(sorted(temporal.items()))


def clientes_recurrentes(limite: int = 10) -> list[dict]:
    """Clientes ordenados por número de compras."""
    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT cliente,
                   COUNT(*) as compras,
                   COALESCE(SUM(total_boleta), 0) as ingresos
            FROM analisis
            WHERE cliente IS NOT NULL
              AND cliente != ''
              AND cliente != 'Sin nombre'
            GROUP BY cliente
            ORDER BY compras DESC, ingresos DESC
            LIMIT ?
            """,
            (limite,),
        ).fetchall()

    return [
        {"cliente": r[0], "compras": r[1], "ingresos": float(r[2] or 0)}
        for r in rows
    ]


def comparar_periodos(dias: int = 30) -> dict:
    """
    Compara el período actual contra el anterior de igual longitud.
    Retorna ingresos, ticket, n_análisis y deltas porcentuales.
    """
    fin = datetime.now()
    inicio_actual = fin - timedelta(days=dias)
    inicio_prev = inicio_actual - timedelta(days=dias)

    def _periodo(ini, end):
        with _conn() as conn:
            r = conn.execute(
                """SELECT COUNT(*), COALESCE(SUM(total_boleta), 0)
                   FROM analisis
                   WHERE fecha_analisis BETWEEN ? AND ?""",
                (ini.isoformat(), end.isoformat()),
            ).fetchone()
        n = r[0] or 0
        total = float(r[1] or 0)
        ticket = (total / n) if n else 0.0
        return {"analisis": n, "ingresos": total, "ticket": ticket}

    actual = _periodo(inicio_actual, fin)
    prev = _periodo(inicio_prev, inicio_actual)

    def _delta(a, b):
        if b == 0:
            return 100.0 if a > 0 else 0.0
        return round((a - b) / b * 100, 1)

    return {
        "actual": actual,
        "previo": prev,
        "delta_ingresos_pct": _delta(actual["ingresos"], prev["ingresos"]),
        "delta_analisis_pct": _delta(actual["analisis"], prev["analisis"]),
        "delta_ticket_pct":   _delta(actual["ticket"],   prev["ticket"]),
    }


def productos_que_crecen(dias: int = 30, top: int = 10) -> list[dict]:
    """
    Productos con mayor crecimiento de ingresos vs período anterior.
    """
    fin = datetime.now()
    inicio_actual = fin - timedelta(days=dias)
    inicio_prev = inicio_actual - timedelta(days=dias)

    actual = {m["nombre"]: m for m in
              agregar_medicamentos_vendidos(inicio_actual, fin, limite=1000)}
    previo = {m["nombre"]: m for m in
              agregar_medicamentos_vendidos(inicio_prev, inicio_actual, limite=1000)}

    crecimiento = []
    for nombre, cur in actual.items():
        prev_ing = float(previo.get(nombre, {}).get("ingresos", 0))
        cur_ing = float(cur["ingresos"])
        delta = cur_ing - prev_ing
        delta_pct = 100.0 if prev_ing == 0 and cur_ing > 0 else (
            round((cur_ing - prev_ing) / prev_ing * 100, 1) if prev_ing > 0 else 0.0
        )
        crecimiento.append({
            "nombre": nombre,
            "ingresos_actual": cur_ing,
            "ingresos_previo": prev_ing,
            "delta_abs": round(delta, 2),
            "delta_pct": delta_pct,
        })

    crecimiento.sort(key=lambda x: x["delta_abs"], reverse=True)
    return crecimiento[:top]


def kpis_generales() -> dict:
    """KPIs agregados globales (todo el histórico)."""
    with _conn() as conn:
        total_analisis = conn.execute(
            "SELECT COUNT(*) FROM analisis"
        ).fetchone()[0] or 0
        ingresos_total = float(conn.execute(
            "SELECT COALESCE(SUM(total_boleta), 0) FROM analisis"
        ).fetchone()[0] or 0)
        total_meds = conn.execute(
            "SELECT COALESCE(SUM(num_medicamentos), 0) FROM analisis"
        ).fetchone()[0] or 0
        clientes_unicos = conn.execute(
            """SELECT COUNT(DISTINCT cliente) FROM analisis
               WHERE cliente IS NOT NULL AND cliente != ''
                 AND cliente != 'Sin nombre'"""
        ).fetchone()[0] or 0

    promedio = ingresos_total / total_analisis if total_analisis else 0
    return {
        "total_analisis":    total_analisis,
        "ingresos_totales":  ingresos_total,
        "ticket_promedio":   promedio,
        "clientes_unicos":   clientes_unicos,
        "medicamentos_vendidos_total": int(total_meds),
    }
