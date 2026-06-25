# Pipeline de Inteligencia Documental

Sistema end-to-end que ingiere documentos no estructurados (facturas, contratos,
reportes), los **clasifica**, **extrae** sus campos con un LLM hacia un esquema
validado, aplica un **framework de calidad de datos**, los carga a un
**warehouse**, y permite **preguntas en lenguaje natural** (RAG + agente).
Incluye un **componente de entrenamiento** real en PyTorch/Hugging Face
(clasificador, destilación de modelo y embeddings).

> **Idea clave de ingeniería:** el pipeline corre en **dos modos** con la misma
> interfaz. Por defecto, **modo offline** (sin AWS ni GPU): pdfplumber + reglas +
> TF-IDF + SQLite — pensado para correr la demo completa en cualquier máquina. Con
> variables de entorno, **modo producción**: Amazon Textract + Bedrock + embeddings
> densos + Redshift. Cambiar de modo no toca el código del pipeline, solo la
> configuración.

---

## Quickstart (modo offline, sin credenciales)

```bash
pip install -r requirements.txt
python -m scripts.run_demo            # genera datos, procesa, reconcilia, evalúa, Q&A
python -m pytest tests/ -v            # 7 tests, todo offline
```

`run_demo` genera documentos sintéticos en `samples/`, ejecuta el pipeline
completo e imprime:

- resultado por documento (tipo, ruta, confianza, incidencias, PII);
- la **cola de revisión humana** con el motivo (una factura sintética viene
  deliberadamente descuadrada para que el guardarraíl la atrape);
- **reconciliación** e integridad de los totales cargados vs. ground truth;
- un **scorecard** (accuracy de clasificación, validez de esquema, F1 por campo);
- ejemplos de **Q&A agéntico** (consulta estructurada vs. búsqueda semántica).

Demo interactiva:

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

---

## Cómo se ve en producción

Define las variables que correspondan (ver `.env.example`) y las *factories*
seleccionan los proveedores automáticamente:

```bash
export ANTHROPIC_API_KEY=sk-ant-...        # o Bedrock:
export AWS_REGION=us-east-1
export BEDROCK_MODEL_ID=anthropic.claude-3-5-sonnet-20241022-v2:0
export WAREHOUSE_DSN=postgresql+psycopg://user:pass@host:5432/db
export EMBEDDING_MODEL_NAME=Alibaba-NLP/gte-multilingual-base
```

La orquestación en AWS está en `infra/template.yaml` (AWS SAM): `S3 → EventBridge
→ Step Functions` sobre `Textract → Bedrock → validación → carga`, con los fallos
a una cola **SQS** de revisión humana. El sub-loop de extracción/validación con
reintentos y human-in-the-loop está modelado con **LangGraph** en
`src/graph_langgraph.py`.

Ver **[docs/architecture.md](docs/architecture.md)** para el diagrama y las
decisiones de diseño.

---

## Componente de entrenamiento (PyTorch / Hugging Face)

Tres caminos, de menor a mayor esfuerzo (detalle en `docs/architecture.md`):

| Camino | Script | Qué hace |
|--------|--------|----------|
| **A. Clasificador** | `training/classifier/train.py` | fine-tunea xlm-roberta para el tipo de documento |
| **B. Destilación** | `training/distillation/{prepare_data,train}.py` | el maestro (Claude) etiqueta → alumno (Qwen2.5-3B, QLoRA) emite JSON válido barato |
| **C. Embeddings** | `training/embeddings/train.py` | bi-encoder (gte-multilingual) + reranker para el RAG |

```bash
pip install -e ".[train,llm]"
python -m training.classifier.train --epochs 3
python -m training.distillation.prepare_data        # requiere maestro LLM
python -m training.distillation.train --epochs 3     # requiere GPU
python -m training.embeddings.train --train-reranker
```

La **destilación** es el argumento central de costo: medimos validez de esquema,
F1 de campos, acuerdo con el maestro y **costo/latencia online vs. destilado**.

---

## Evaluación

`eval/scorecard.py` produce un scorecard unificado contra un conjunto dorado:
accuracy de clasificación, validez de esquema, F1 por campo (macro-F1),
% enviado a revisión, latencia p50/p95 y costo por 1000 documentos. Es el
instrumento para justificar decisiones técnicas con números.

> En modo offline el extractor heurístico parsea el formato sintético conocido,
> así que el F1 sale muy alto **por diseño**: sirve para validar el cableado
> end-to-end. El valor real del scorecard aparece al medir el LLM (o el modelo
> destilado) sobre layouts variados y documentos reales.

---

## Estructura del proyecto

```
doc-intelligence-pipeline/
├── schemas/            # contratos de datos Pydantic (invoice, contract, report)
├── src/
│   ├── config.py       # selección de proveedor por entorno (los dos modos)
│   ├── ocr.py          # pdfplumber | Textract
│   ├── classification.py
│   ├── extraction.py   # heurístico | Anthropic | Bedrock | destilado (tool use)
│   ├── validation.py   # framework de calidad + chequeos deterministas
│   ├── pii.py          # detección/enmascaramiento de PII
│   ├── rag.py          # TF-IDF | sentence-transformers | pgvector
│   ├── agent.py        # Q&A agéntico (ruteo estructurado vs. semántico)
│   ├── warehouse.py    # SQLite | Redshift/Postgres + reconciliación
│   ├── pipeline.py     # orquestador end-to-end (offline)
│   └── graph_langgraph.py  # loop extracción/validación con LangGraph (prod)
├── data/synthetic/     # generador de PDFs + ground truth
├── training/           # clasificador · destilación · embeddings
├── eval/scorecard.py   # métricas unificadas
├── app/streamlit_app.py
├── tests/              # pytest (offline)
├── infra/template.yaml # AWS SAM (Step Functions, SQS, etc.)
├── scripts/run_demo.py
└── docs/architecture.md
```

---

## Estado de verificación (honesto)

| Parte | Estado |
|-------|--------|
| Pipeline offline end-to-end (OCR→clasif→extracción→validación→warehouse→RAG→Q&A) | **Probado**: `scripts/run_demo` y 7 tests pasan |
| Generación de datos sintéticos + reconciliación + scorecard | **Probado** |
| Guardarraíl de validación → revisión humana | **Probado** (factura descuadrada va a revisión) |
| Extracción con Anthropic/Bedrock (tool use) | **Escrito y listo**; requiere `ANTHROPIC_API_KEY` o credenciales AWS (no se probó sin clave) |
| Entrenamiento (clasificador, destilación QLoRA, embeddings) | **Escrito y listo**; requiere GPU + descarga de modelos de Hugging Face |
| RAG denso (sentence-transformers) + pgvector | **Escrito y listo**; requiere descarga de modelos / Postgres |
| Orquestación LangGraph + AWS SAM | **Escrito y listo**; requiere `langgraph` / cuenta AWS |
| Integración con SageMaker (training + deploy + extractor) | **Escrito y listo**; requiere credenciales AWS y rol IAM (no se probó sin cuenta AWS) |

El núcleo offline se probó en este entorno. Las rutas de LLM, AWS y entrenamiento
están escritas para correr en tu entorno con credenciales/GPU; no se ejecutaron
aquí porque el sandbox no tiene clave de API, AWS ni acceso a Hugging Face.

---

## Por qué este proyecto para un rol de AI Engineer

- **RAG, embeddings y búsqueda semántica** (recuperar + reordenar).
- **LLMs y salida estructurada** con *tool use* y validación de esquema.
- **PyTorch / Hugging Face**: fine-tuning real (clasificador, destilación, embeddings).
- **Despliegue en AWS**: Textract, Bedrock, Step Functions, SQS, Redshift.
- Apoyado en fortalezas de **ingeniería de datos**: validación de calidad,
  reconciliación, manejo de PII, colas de error — el ~70% de un pipeline
  documental que ya dominas, ahora con una capa de GenAI encima.
