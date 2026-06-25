"""Scorecard de evaluación unificado.

Compara la salida del pipeline contra un conjunto dorado (ground_truth.json) y
reporta métricas que importan para un sistema documental en producción:

  * Exactitud de clasificación
  * F1 de campos (precisión/recall por campo extraído)
  * Validez de esquema (% de extracciones que parsean y validan)
  * % enviado a revisión humana
  * Latencia p50/p95 (si se proveen tiempos)
  * Costo por 1000 documentos (online vs destilado, si se proveen)

Es el instrumento para justificar decisiones: "el modelo destilado baja el costo
de X a Y manteniendo F1 en Z".
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any


@dataclass
class FieldScore:
    field: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def support(self) -> int:
        return self.tp + self.fp + self.fn


@dataclass
class Scorecard:
    n_docs: int = 0
    classification_correct: int = 0
    schema_valid: int = 0
    sent_to_review: int = 0
    field_scores: dict[str, FieldScore] = field(default_factory=dict)
    latencies_ms: list[float] = field(default_factory=list)
    cost_online_per_1k: float | None = None
    cost_distilled_per_1k: float | None = None

    # ---------------- acumulación ----------------
    def _fs(self, name: str) -> FieldScore:
        if name not in self.field_scores:
            self.field_scores[name] = FieldScore(field=name)
        return self.field_scores[name]

    def add_field_comparison(self, predicted: dict[str, Any], truth: dict[str, Any]) -> None:
        keys = set(truth) | set(predicted)
        for k in keys:
            if k in ("line_items", "parties", "metrics", "meta"):
                continue  # campos compuestos: se evalúan aparte / omitidos para F1 simple
            pv, tv = predicted.get(k), truth.get(k)
            fs = self._fs(k)
            if tv in (None, "", []):
                if pv not in (None, "", []):
                    fs.fp += 1
                continue
            if _norm(pv) == _norm(tv):
                fs.tp += 1
            else:
                fs.fn += 1
                if pv not in (None, "", []):
                    fs.fp += 1

    # ---------------- métricas agregadas ----------------
    @property
    def classification_accuracy(self) -> float:
        return self.classification_correct / self.n_docs if self.n_docs else 0.0

    @property
    def schema_validity(self) -> float:
        return self.schema_valid / self.n_docs if self.n_docs else 0.0

    @property
    def review_rate(self) -> float:
        return self.sent_to_review / self.n_docs if self.n_docs else 0.0

    @property
    def macro_f1(self) -> float:
        scored = [fs for fs in self.field_scores.values() if fs.support > 0]
        if not scored:
            return 0.0
        return sum(fs.f1 for fs in scored) / len(scored)

    def latency_p(self, pct: float) -> float | None:
        if not self.latencies_ms:
            return None
        s = sorted(self.latencies_ms)
        idx = min(len(s) - 1, int(pct / 100 * len(s)))
        return s[idx]

    # ---------------- salida ----------------
    def summary(self) -> dict[str, Any]:
        out = {
            "n_docs": self.n_docs,
            "classification_accuracy": round(self.classification_accuracy, 3),
            "schema_validity": round(self.schema_validity, 3),
            "macro_f1": round(self.macro_f1, 3),
            "review_rate": round(self.review_rate, 3),
            "field_f1": {
                k: round(v.f1, 3)
                for k, v in sorted(self.field_scores.items())
                if v.support > 0
            },
        }
        if self.latencies_ms:
            out["latency_ms"] = {
                "p50": round(median(self.latencies_ms), 1),
                "p95": round(self.latency_p(95) or 0, 1),
            }
        if self.cost_online_per_1k is not None or self.cost_distilled_per_1k is not None:
            out["cost_per_1k_docs"] = {
                "online": self.cost_online_per_1k,
                "distilled": self.cost_distilled_per_1k,
            }
        return out

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.summary(), ensure_ascii=False, indent=2), encoding="utf-8")

    def render(self) -> str:
        s = self.summary()
        lines = [
            "==================== SCORECARD ====================",
            f"Documentos evaluados : {s['n_docs']}",
            f"Exactitud clasificación: {s['classification_accuracy']:.1%}",
            f"Validez de esquema   : {s['schema_validity']:.1%}",
            f"Macro-F1 de campos   : {s['macro_f1']:.3f}",
            f"% a revisión humana  : {s['review_rate']:.1%}",
            "--- F1 por campo ---",
        ]
        for k, v in s["field_f1"].items():
            lines.append(f"  {k:<18}: {v:.3f}")
        if "latency_ms" in s:
            lines.append(f"Latencia p50/p95 ms  : {s['latency_ms']['p50']}/{s['latency_ms']['p95']}")
        if "cost_per_1k_docs" in s:
            c = s["cost_per_1k_docs"]
            lines.append(f"Costo/1k (online|destilado): {c['online']} | {c['distilled']}")
        lines.append("===================================================")
        return "\n".join(lines)


def _norm(v: Any) -> str:
    """Normaliza valores para comparar (números, fechas, strings)."""
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.2f}"
    if isinstance(v, int):
        return f"{float(v):.2f}"
    return str(v).strip().lower()


def evaluate_results(results: list, ground_truth: dict[str, dict]) -> Scorecard:
    """Construye el scorecard a partir de los ProcessResult del pipeline.

    `results` son objetos con .source_uri, .document_type, .document, .route.
    `ground_truth` mapea nombre_archivo -> {document_type, fields}.
    """
    card = Scorecard()
    for r in results:
        fname = Path(r.source_uri).name
        gt = ground_truth.get(fname)
        if gt is None:
            continue
        card.n_docs += 1
        if getattr(r, "document_type", None) and r.document_type.value == gt["document_type"]:
            card.classification_correct += 1
        if r.route == "review":
            card.sent_to_review += 1
        if r.document is not None:
            card.schema_valid += 1  # si hay objeto, parseó y validó el esquema
            predicted = r.document.model_dump(mode="json")
            card.add_field_comparison(predicted, gt["fields"])
    return card
