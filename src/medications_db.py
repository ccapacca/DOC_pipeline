"""
Base de datos de medicamentos con categorías, precios, márgenes y stock.
Refleja los productos reales de DEVIOZ Farmacia Digital.
"""

MEDICATIONS: dict[str, dict] = {
    "paracetamol 500mg gf": {
        "nombre_comercial": "Paracetamol 500mg GF",
        "categoria": "Analgésico/Antipirético",
        "precio_promedio": 5.50,
        "margen_minimo": 1.10,
        "stock_actual": 200,
    },
    "ibuprofeno 400mg": {
        "nombre_comercial": "Ibuprofeno 400mg",
        "categoria": "AINE",
        "precio_promedio": 6.00,
        "margen_minimo": 1.20,
        "stock_actual": 180,
    },
    "naproxeno 550mg": {
        "nombre_comercial": "Naproxeno 550mg",
        "categoria": "AINE",
        "precio_promedio": 7.00,
        "margen_minimo": 1.40,
        "stock_actual": 120,
    },
    "antigripal forte": {
        "nombre_comercial": "Antigripal Forte",
        "categoria": "Antigripal",
        "precio_promedio": 4.00,
        "margen_minimo": 0.80,
        "stock_actual": 300,
    },
    "amoxicilina 500mg": {
        "nombre_comercial": "Amoxicilina 500mg",
        "categoria": "Antibiótico",
        "precio_promedio": 18.50,
        "margen_minimo": 4.00,
        "stock_actual": 80,
    },
    "ciprofloxacino 500mg": {
        "nombre_comercial": "Ciprofloxacino 500mg",
        "categoria": "Antibiótico",
        "precio_promedio": 22.00,
        "margen_minimo": 5.00,
        "stock_actual": 60,
    },
    "azitromicina 500mg": {
        "nombre_comercial": "Azitromicina 500mg",
        "categoria": "Antibiótico",
        "precio_promedio": 35.00,
        "margen_minimo": 8.00,
        "stock_actual": 45,
    },
    "loratadina 10mg": {
        "nombre_comercial": "Loratadina 10mg",
        "categoria": "Antihistamínico",
        "precio_promedio": 8.00,
        "margen_minimo": 1.60,
        "stock_actual": 200,
    },
    "cetirizina 10mg": {
        "nombre_comercial": "Cetirizina 10mg",
        "categoria": "Antihistamínico",
        "precio_promedio": 12.00,
        "margen_minimo": 2.50,
        "stock_actual": 160,
    },
    "omeprazol 20mg": {
        "nombre_comercial": "Omeprazol 20mg",
        "categoria": "Protector Gástrico",
        "precio_promedio": 3.00,
        "margen_minimo": 0.60,
        "stock_actual": 250,
    },
    "ranitidina 150mg": {
        "nombre_comercial": "Ranitidina 150mg",
        "categoria": "Protector Gástrico",
        "precio_promedio": 9.50,
        "margen_minimo": 2.00,
        "stock_actual": 180,
    },
    "sales de rehidratacion oral": {
        "nombre_comercial": "Sales de Rehidratación Oral",
        "categoria": "Rehidratante",
        "precio_promedio": 2.00,
        "margen_minimo": 0.40,
        "stock_actual": 350,
    },
}


def obtener_medicamento(nombre: str) -> dict | None:
    """Busca un medicamento por nombre (case-insensitive, búsqueda parcial)."""
    nombre_lower = nombre.lower().strip()
    # Exact match first
    if nombre_lower in MEDICATIONS:
        return MEDICATIONS[nombre_lower]
    # Partial match
    for key, val in MEDICATIONS.items():
        if nombre_lower in key or key in nombre_lower:
            return val
    return None


def obtener_todos() -> dict:
    return MEDICATIONS


def calcular_ingresos(medicamento: str, cantidad: int, precio: float) -> dict | None:
    med = obtener_medicamento(medicamento)
    if not med:
        return None
    ingreso_total = cantidad * precio
    margen_total = cantidad * med["margen_minimo"]
    return {
        "ingreso": round(ingreso_total, 2),
        "margen": round(margen_total, 2),
        "margen_porcentaje": round(margen_total / ingreso_total * 100, 1) if ingreso_total > 0 else 0,
    }


def resumen_por_categoria() -> dict[str, dict]:
    """Agrupa medicamentos por categoría con totales de stock e ingresos potenciales."""
    cats: dict[str, dict] = {}
    for med in MEDICATIONS.values():
        cat = med["categoria"]
        if cat not in cats:
            cats[cat] = {"medicamentos": 0, "stock_total": 0, "ingreso_potencial": 0.0}
        cats[cat]["medicamentos"] += 1
        cats[cat]["stock_total"] += med["stock_actual"]
        cats[cat]["ingreso_potencial"] += round(med["stock_actual"] * med["precio_promedio"], 2)
    return cats
