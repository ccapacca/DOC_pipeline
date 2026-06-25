"""Carga al warehouse y reconciliación.

  * Offline: SQLite (stdlib) -> corre en cualquier parte.
  * Producción: Redshift/Postgres vía DSN (SQLAlchemy). Mismo interfaz.

Modela dos destinos: `documents` (cargados) y `review_queue` (a revisión humana),
replicando el patrón DLQ/cola de tu CV. La reconciliación compara lo procesado
contra lo cargado y valida agregados (ej. sumas de totales).
"""
from __future__ import annotations

import abc
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from schemas.base import BaseDocument
from src.config import SETTINGS, Settings
from src.validation import ValidationResult


@dataclass
class LoadRecord:
    source_uri: str
    document_type: str
    status: str  # loaded | review
    confidence: float
    payload: dict


class BaseWarehouse(abc.ABC):
    @abc.abstractmethod
    def init_schema(self) -> None: ...
    @abc.abstractmethod
    def reset_schema(self) -> None: ...
    @abc.abstractmethod
    def persist(self, doc: BaseDocument, result: ValidationResult) -> str: ...
    @abc.abstractmethod
    def counts(self) -> dict[str, int]: ...
    @abc.abstractmethod
    def sum_invoice_totals(self) -> float: ...
    @abc.abstractmethod
    def fetch_documents(self, document_type: str | None = None) -> list[dict]: ...


class SQLiteWarehouse(BaseWarehouse):
    name = "sqlite"

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_uri TEXT,
                    document_type TEXT,
                    status TEXT,
                    confidence REAL,
                    payload TEXT,
                    issues TEXT,
                    created_at TEXT
                );
                CREATE TABLE IF NOT EXISTS review_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_uri TEXT,
                    document_type TEXT,
                    confidence REAL,
                    payload TEXT,
                    issues TEXT,
                    created_at TEXT
                );
                """
            )

    def reset_schema(self) -> None:
        """Borra todos los datos (no la estructura). Útil para que la demo
        sea reproducible: misma entrada -> misma salida, sin residuos."""
        with self._conn() as c:
            c.execute("DELETE FROM documents")
            c.execute("DELETE FROM review_queue")

    def persist(self, doc: BaseDocument, result: ValidationResult) -> str:
        dtype = doc.meta.document_type.value if doc.meta else "unknown"
        payload = json.dumps(doc.model_dump(mode="json"), ensure_ascii=False)
        issues = json.dumps(
            [{"dimension": i.dimension, "field": i.field, "severity": i.severity.value, "message": i.message}
             for i in result.issues],
            ensure_ascii=False,
        )
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as c:
            if result.route.value == "load":
                c.execute(
                    "INSERT INTO documents (source_uri, document_type, status, confidence, payload, issues, created_at)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (doc.meta.source_uri if doc.meta else "", dtype, "loaded", result.confidence, payload, issues, now),
                )
            else:
                c.execute(
                    "INSERT INTO review_queue (source_uri, document_type, confidence, payload, issues, created_at)"
                    " VALUES (?,?,?,?,?,?)",
                    (doc.meta.source_uri if doc.meta else "", dtype, result.confidence, payload, issues, now),
                )
        return result.route.value

    def counts(self) -> dict[str, int]:
        with self._conn() as c:
            loaded = c.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            review = c.execute("SELECT COUNT(*) FROM review_queue").fetchone()[0]
        return {"loaded": loaded, "review": review}

    def sum_invoice_totals(self) -> float:
        total = 0.0
        with self._conn() as c:
            rows = c.execute(
                "SELECT payload FROM documents WHERE document_type='invoice'"
            ).fetchall()
        for (payload,) in rows:
            total += float(json.loads(payload).get("total", 0) or 0)
        return round(total, 2)

    def fetch_documents(self, document_type: str | None = None) -> list[dict]:
        q = "SELECT payload FROM documents"
        args: tuple = ()
        if document_type:
            q += " WHERE document_type=?"
            args = (document_type,)
        with self._conn() as c:
            rows = c.execute(q, args).fetchall()
        return [json.loads(p) for (p,) in rows]


class ExternalWarehouse(BaseWarehouse):
    """Redshift/Postgres vía SQLAlchemy. Requiere driver + DSN; corre en tu entorno."""

    name = "external"

    def __init__(self, dsn: str):
        from sqlalchemy import create_engine  # import perezoso

        self.engine = create_engine(dsn)
        self.init_schema()

    def init_schema(self) -> None:
        from sqlalchemy import text

        ddl = [
            """CREATE TABLE IF NOT EXISTS documents (
                id BIGINT IDENTITY(1,1), source_uri VARCHAR(1024), document_type VARCHAR(64),
                status VARCHAR(32), confidence FLOAT, payload SUPER, issues SUPER, created_at TIMESTAMP)""",
            """CREATE TABLE IF NOT EXISTS review_queue (
                id BIGINT IDENTITY(1,1), source_uri VARCHAR(1024), document_type VARCHAR(64),
                confidence FLOAT, payload SUPER, issues SUPER, created_at TIMESTAMP)""",
        ]
        with self.engine.begin() as conn:
            for stmt in ddl:
                try:
                    conn.execute(text(stmt))
                except Exception as exc:  # noqa: BLE001 (DDL varía Redshift vs Postgres)
                    print(f"[warehouse] DDL omitido: {exc}")

    def reset_schema(self) -> None:
        from sqlalchemy import text

        with self.engine.begin() as conn:
            conn.execute(text("DELETE FROM documents"))
            conn.execute(text("DELETE FROM review_queue"))

    def persist(self, doc: BaseDocument, result: ValidationResult) -> str:
        from sqlalchemy import text

        dtype = doc.meta.document_type.value if doc.meta else "unknown"
        payload = json.dumps(doc.model_dump(mode="json"), ensure_ascii=False)
        issues = json.dumps([i.__dict__ for i in result.issues], ensure_ascii=False, default=str)
        now = datetime.now(timezone.utc).isoformat()
        table = "documents" if result.route.value == "load" else "review_queue"
        cols = "(source_uri, document_type, status, confidence, payload, issues, created_at)"
        vals = "(:s,:d,:st,:c,:p,:i,:t)" if table == "documents" else None
        with self.engine.begin() as conn:
            if table == "documents":
                conn.execute(text(f"INSERT INTO documents {cols} VALUES {vals}"),
                             {"s": doc.meta.source_uri, "d": dtype, "st": "loaded",
                              "c": result.confidence, "p": payload, "i": issues, "t": now})
            else:
                conn.execute(text("INSERT INTO review_queue (source_uri, document_type, confidence, payload, issues, created_at)"
                                  " VALUES (:s,:d,:c,:p,:i,:t)"),
                             {"s": doc.meta.source_uri, "d": dtype, "c": result.confidence,
                              "p": payload, "i": issues, "t": now})
        return result.route.value

    def counts(self) -> dict[str, int]:
        from sqlalchemy import text

        with self.engine.connect() as conn:
            loaded = conn.execute(text("SELECT COUNT(*) FROM documents")).scalar()
            review = conn.execute(text("SELECT COUNT(*) FROM review_queue")).scalar()
        return {"loaded": int(loaded), "review": int(review)}

    def sum_invoice_totals(self) -> float:
        from sqlalchemy import text

        with self.engine.connect() as conn:
            val = conn.execute(
                text("SELECT COALESCE(SUM(CAST(payload.total AS FLOAT)),0) FROM documents WHERE document_type='invoice'")
            ).scalar()
        return round(float(val or 0), 2)

    def fetch_documents(self, document_type: str | None = None) -> list[dict]:
        from sqlalchemy import text

        q = "SELECT payload FROM documents"
        params: dict = {}
        if document_type:
            q += " WHERE document_type=:d"
            params = {"d": document_type}
        with self.engine.connect() as conn:
            rows = conn.execute(text(q), params).fetchall()
        return [json.loads(r[0]) if isinstance(r[0], str) else r[0] for r in rows]


def get_warehouse(settings: Settings = SETTINGS) -> BaseWarehouse:
    if settings.use_external_warehouse():
        try:
            return ExternalWarehouse(settings.warehouse_dsn)
        except Exception as exc:  # noqa: BLE001
            print(f"[warehouse] Externo no disponible ({exc}); usando SQLite.")
    return SQLiteWarehouse(settings.sqlite_path)


# --------------------------------------------------------------------------- #
# Reconciliación
# --------------------------------------------------------------------------- #


@dataclass
class ReconciliationReport:
    processed: int
    loaded: int
    review: int
    expected_invoice_total: float | None
    actual_invoice_total: float
    matched: bool
    notes: list[str]


def reconcile(
    warehouse: BaseWarehouse,
    processed: int,
    expected_invoice_total: float | None = None,
) -> ReconciliationReport:
    """Compara lo procesado contra lo persistido y valida agregados."""
    counts = warehouse.counts()
    actual_total = warehouse.sum_invoice_totals()
    notes: list[str] = []

    accounted = counts["loaded"] + counts["review"]
    if accounted != processed:
        notes.append(f"Descuadre de conteo: procesados={processed}, persistidos={accounted}")

    matched = True
    if expected_invoice_total is not None:
        scale = max(abs(expected_invoice_total), 1.0)
        if abs(expected_invoice_total - actual_total) > 0.02 * scale:
            matched = False
            notes.append(
                f"Descuadre de montos: esperado={expected_invoice_total:.2f}, real={actual_total:.2f}"
            )
    if not notes:
        notes.append("Reconciliación OK")

    return ReconciliationReport(
        processed=processed,
        loaded=counts["loaded"],
        review=counts["review"],
        expected_invoice_total=expected_invoice_total,
        actual_invoice_total=actual_total,
        matched=matched,
        notes=notes,
    )
