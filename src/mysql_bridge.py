"""
Bridge MySQL → analytics: lee sales_analysis de devioz_db y lo convierte
al mismo formato que src/database.py usa desde SQLite, para que analytics.py
funcione con datos reales de Farmaciadevoz sin cambiar su interfaz.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path

_MYSQL_AVAILABLE = False
try:
    import pymysql
    _MYSQL_AVAILABLE = True
except ImportError:
    pass


def _mysql_conn():
    """Conexión a devioz_db. Retorna None si pymysql no está disponible."""
    if not _MYSQL_AVAILABLE:
        return None
    try:
        return pymysql.connect(
            host=os.getenv("MYSQL_HOST", "127.0.0.1"),
            port=int(os.getenv("MYSQL_PORT", "3007")),
            user=os.getenv("MYSQL_USER", "root"),
            password=os.getenv("MYSQL_PASSWORD", ""),
            database=os.getenv("MYSQL_DATABASE", "devioz_db"),
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
            connect_timeout=3,
        )
    except Exception:
        return None


def sync_mysql_to_sqlite() -> int:
    """
    Copia filas nuevas de MySQL sales_analysis → SQLite analisis.
    Retorna el número de filas sincronizadas.
    Solo corre si pymysql está disponible y MySQL responde.
    """
    conn_my = _mysql_conn()
    if conn_my is None:
        return 0

    from src.database import DB_PATH, init_db
    import sqlite3

    init_db()
    synced = 0

    try:
        with conn_my.cursor() as cur:
            cur.execute("""
                SELECT sa.id, sa.order_id, sa.extraccion_json, sa.analisis_json,
                       sa.insights_json, sa.resultado_json, sa.created_at,
                       o.total, o.order_number,
                       u.name as cliente
                FROM sales_analysis sa
                JOIN orders o ON sa.order_id = o.id
                JOIN users u ON o.user_id = u.id
                WHERE sa.status = 'extracted'
                ORDER BY sa.created_at DESC
                LIMIT 500
            """)
            rows = cur.fetchall()

        with sqlite3.connect(DB_PATH) as sq:
            for r in rows:
                # Skip if already in SQLite (by order_number match)
                existing = sq.execute(
                    "SELECT id FROM analisis WHERE numero_boleta = ?",
                    (r["order_number"],),
                ).fetchone()
                if existing:
                    continue

                ext = r["extraccion_json"]
                if isinstance(ext, str):
                    try:
                        ext = json.loads(ext)
                    except Exception:
                        ext = {}

                meds = ext.get("medicamentos", []) if isinstance(ext, dict) else []

                sq.execute("""
                    INSERT INTO analisis
                        (cliente, fecha_analisis, numero_boleta, total_boleta,
                         num_medicamentos, resultado_json, extraccion_json,
                         analisis_json, insights_json, notas)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    r["cliente"] or "—",
                    str(r["created_at"])[:19],
                    r["order_number"],
                    float(r["total"] or 0),
                    len(meds),
                    r["resultado_json"] if isinstance(r["resultado_json"], str)
                        else json.dumps(r["resultado_json"] or {}, ensure_ascii=False),
                    r["extraccion_json"] if isinstance(r["extraccion_json"], str)
                        else json.dumps(r["extraccion_json"] or {}, ensure_ascii=False),
                    r["analisis_json"] if isinstance(r["analisis_json"], str)
                        else json.dumps(r["analisis_json"] or {}, ensure_ascii=False),
                    r["insights_json"] if isinstance(r["insights_json"], str)
                        else json.dumps(r["insights_json"] or {}, ensure_ascii=False),
                    f"Sync desde MySQL (order_id={r['order_id']})",
                ))
                synced += 1

            sq.commit()
    except Exception as e:
        pass
    finally:
        conn_my.close()

    return synced


def guardar_en_mysql(
    resultado_json: dict,
    extraccion: dict,
    analisis: dict,
    insights: dict,
    original_filename: str | None = None,
    order_id: int | None = None,
) -> bool:
    """
    Persiste un resultado de análisis en la tabla sales_analysis de MySQL (devioz_db).
    source='manual_pipeline' para diferenciarlo de análisis automáticos de Laravel.
    Retorna True si se guardó correctamente.
    """
    conn = _mysql_conn()
    if conn is None:
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO sales_analysis
                    (order_id, source, original_filename, file_path,
                     extraccion_json, analisis_json, insights_json, resultado_json,
                     status, extracted_at, created_at, updated_at)
                VALUES (%s, %s, %s, NULL, %s, %s, %s, %s, 'extracted', NOW(), NOW(), NOW())
                """,
                (
                    order_id,
                    "manual_pipeline",
                    original_filename,
                    json.dumps(extraccion,     ensure_ascii=False),
                    json.dumps(analisis,       ensure_ascii=False),
                    json.dumps(insights,       ensure_ascii=False),
                    json.dumps(resultado_json, ensure_ascii=False),
                ),
            )
            conn.commit()
        return True
    except Exception:
        return False
    finally:
        conn.close()


def mysql_available() -> bool:
    conn = _mysql_conn()
    if conn:
        conn.close()
        return True
    return False
