"""
Gestor de BD SQLite para histórico de análisis de agentes CrewAI.
Persiste resultados y metadata para buscar/reutilizar sin re-procesar.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "outputs" / "analisis.db"


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    """Crea la tabla si no existe."""
    with _conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analisis (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cliente TEXT,
                fecha_analisis TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                numero_boleta TEXT,
                total_boleta REAL,
                num_medicamentos INTEGER,
                resultado_json TEXT,
                extraccion_json TEXT,
                analisis_json TEXT,
                insights_json TEXT,
                notas TEXT
            )
        """)


def guardar_analisis(
    cliente: str,
    numero_boleta: str,
    total_boleta: float,
    medicamentos: list,
    resultado_json: dict,
    extraccion: dict,
    analisis: dict,
    insights: dict,
    notas: str = "",
) -> int:
    """Inserta un análisis y devuelve su ID."""
    init_db()
    with _conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO analisis
                (cliente, numero_boleta, total_boleta, num_medicamentos,
                 resultado_json, extraccion_json, analisis_json, insights_json, notas)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cliente,
                numero_boleta,
                float(total_boleta or 0),
                len(medicamentos or []),
                json.dumps(resultado_json, ensure_ascii=False, default=str),
                json.dumps(extraccion,     ensure_ascii=False, default=str),
                json.dumps(analisis,       ensure_ascii=False, default=str),
                json.dumps(insights,       ensure_ascii=False, default=str),
                notas,
            ),
        )
        return cur.lastrowid


def obtener_analisis(id_analisis: int) -> dict | None:
    """Obtiene un análisis completo por ID."""
    init_db()
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM analisis WHERE id = ?", (id_analisis,)
        ).fetchone()
    if not row:
        return None
    return {
        "id":            row[0],
        "cliente":       row[1],
        "fecha":         row[2],
        "numero_boleta": row[3],
        "total":         row[4],
        "num_medicamentos": row[5],
        "resultado":     json.loads(row[6]) if row[6] else {},
        "extraccion":    json.loads(row[7]) if row[7] else {},
        "analisis":      json.loads(row[8]) if row[8] else {},
        "insights":      json.loads(row[9]) if row[9] else {},
        "notas":         row[10],
    }


def listar_analisis(limite: int = 50, cliente: str = "") -> list[dict]:
    """Lista análisis recientes, opcionalmente filtrados por cliente."""
    init_db()
    with _conn() as conn:
        if cliente:
            rows = conn.execute(
                """
                SELECT id, cliente, fecha_analisis, numero_boleta,
                       total_boleta, num_medicamentos
                FROM analisis
                WHERE cliente LIKE ?
                ORDER BY fecha_analisis DESC
                LIMIT ?
                """,
                (f"%{cliente}%", limite),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, cliente, fecha_analisis, numero_boleta,
                       total_boleta, num_medicamentos
                FROM analisis
                ORDER BY fecha_analisis DESC
                LIMIT ?
                """,
                (limite,),
            ).fetchall()
    return [
        {
            "id":             r[0],
            "cliente":        r[1],
            "fecha":          r[2],
            "numero_boleta":  r[3],
            "total":          r[4] or 0.0,
            "medicamentos":   r[5] or 0,
        }
        for r in rows
    ]


def eliminar_analisis(id_analisis: int) -> None:
    """Elimina un análisis por ID."""
    init_db()
    with _conn() as conn:
        conn.execute("DELETE FROM analisis WHERE id = ?", (id_analisis,))


def contar_analisis() -> int:
    init_db()
    with _conn() as conn:
        return conn.execute("SELECT COUNT(*) FROM analisis").fetchone()[0]
