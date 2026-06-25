"""
Vector store con ChromaDB para búsqueda semántica de medicamentos.
Usa embeddings de texto por defecto (sin modelo externo requerido).
"""
from __future__ import annotations

import json
from pathlib import Path

import chromadb

from src.medications_db import MEDICATIONS


class MedicationVectorStore:
    def __init__(self, db_path: str = "outputs/chroma_db"):
        self.db_path = db_path
        Path(db_path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name="medicamentos",
            metadata={"hnsw:space": "cosine"},
        )
        self._populate()

    def _populate(self) -> None:
        if self.collection.count() > 0:
            return

        docs, ids, metas = [], [], []
        for key, med in MEDICATIONS.items():
            text = (
                f"{med['nombre_comercial']}. "
                f"Categoría: {med['categoria']}. "
                f"Precio unitario: S/ {med['precio_promedio']}. "
                f"Stock disponible: {med['stock_actual']} unidades. "
                f"Margen mínimo: S/ {med['margen_minimo']}."
            )
            docs.append(text)
            ids.append(key)
            metas.append({
                "categoria": med["categoria"],
                "precio": str(med["precio_promedio"]),
                "stock": str(med["stock_actual"]),
                "margen": str(med["margen_minimo"]),
            })

        self.collection.add(documents=docs, ids=ids, metadatas=metas)

    def buscar(self, query: str, n_results: int = 5) -> list[dict]:
        """Busca medicamentos similares por texto, devuelve lista normalizada."""
        n = min(n_results, self.collection.count())
        if n == 0:
            return []
        raw = self.collection.query(query_texts=[query], n_results=n)
        results = []
        for i, doc_id in enumerate(raw["ids"][0]):
            results.append({
                "id":        doc_id,
                "texto":     raw["documents"][0][i],
                "metadata":  raw["metadatas"][0][i],
                "distancia": round(raw["distances"][0][i], 4),
            })
        return results

    def obtener_por_categoria(self, categoria: str) -> list[dict]:
        raw = self.collection.get(where={"categoria": categoria})
        return [
            {"id": doc_id, "texto": doc}
            for doc_id, doc in zip(raw["ids"], raw["documents"])
        ]

    def medicamentos_bajo_stock(self, umbral: int = 50) -> list[dict]:
        """Retorna medicamentos cuyo stock es menor al umbral."""
        raw = self.collection.get()
        bajos = []
        for doc_id, meta in zip(raw["ids"], raw["metadatas"]):
            if int(meta.get("stock", 999)) < umbral:
                bajos.append({"id": doc_id, **meta})
        return bajos
