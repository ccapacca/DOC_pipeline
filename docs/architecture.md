# Arquitectura

## Flujo end-to-end

```mermaid
flowchart TD
    A[Documento PDF/imagen<br/>S3 / upload] --> B[OCR<br/>Textract · pdfplumber]
    B --> C[Clasificación<br/>xlm-roberta · heurístico]
    C --> D[Extracción LLM<br/>Bedrock/Anthropic · destilado · heurístico]
    D --> E[PII masking]
    E --> F{Validación de calidad<br/>Pydantic + reglas + chequeos deterministas}
    F -->|pasa| G[(Warehouse<br/>Redshift · SQLite)]
    F -->|falla / baja confianza| H[Cola de revisión humana<br/>SQS]
    H -.corrección.-> D
    G --> I[Indexado RAG<br/>embeddings + pgvector/TF-IDF]
    I --> J[Agente Q&A<br/>ruteo: SQL estructurado | búsqueda semántica]
    G --> K[Dashboard / reconciliación]

    subgraph Orquestación
      direction LR
      SF[Step Functions<br/>macro-flujo] --- LG[LangGraph<br/>loop extracción/validación]
    end
```

## Dos modos, misma interfaz

Cada capa tiene una *factory* (`get_ocr`, `get_classifier`, `get_extractor`,
`get_retriever`, `get_warehouse`) que elige implementación según variables de
entorno. Esto permite **desarrollar y demostrar offline** y **desplegar en AWS**
sin cambiar el código del pipeline.

| Capa | Offline (por defecto) | Producción |
|------|------------------------|------------|
| OCR | pdfplumber | Amazon Textract (FORMS + TABLES) |
| Clasificación | heurística por keywords | xlm-roberta / LayoutLMv3 fine-tuneado |
| Extracción | parser heurístico | Bedrock/Anthropic (tool use) o modelo destilado |
| Embeddings/RAG | TF-IDF | sentence-transformers + reranker, pgvector |
| Warehouse | SQLite | Redshift / Postgres |
| Orquestación | clase Python | Step Functions + LangGraph |

## Decisiones de diseño

1. **Doble orquestación.** Step Functions para el macro-flujo (durable, con
   reintentos y ramas); LangGraph para el sub-loop con estado de
   extracción↔validación↔revisión.
2. **LLM vs. baseline gestionado.** Se compara la extracción con LLM contra
   Amazon Bedrock Data Automation (precio plano por documento) como línea base.
3. **Vector store.** pgvector (reutiliza Postgres) en este repo; OpenSearch como
   nota para escala mayor.
4. **Validación en 3 niveles.** (a) tipos/estructura con Pydantic; (b) reglas de
   negocio; (c) chequeos deterministas (subtotal+impuesto=total) + Great
   Expectations a la carga.
5. **Confianza / anti-alucinación.** Validez de esquema + reglas deterministas +
   self-consistency (varias muestras y acuerdo de campos).
6. **Q&A agéntico.** Enruta entre búsqueda semántica (texto libre) y consulta
   estructurada sobre los campos ya extraídos (agregados/filtros).
7. **PII.** Detección y enmascaramiento antes de indexar/persistir (gobierno de
   datos).
8. **Tipos de documento.** factura / contrato / reporte (extensible vía el
   `SCHEMA_REGISTRY`).

## Trilogía de entrenamiento (PyTorch / Hugging Face)

| Camino | Qué entrena | Modelo base | Técnica | Métricas |
|--------|-------------|-------------|---------|----------|
| **A. Clasificador** | tipo de documento | xlm-roberta-base / LayoutLMv3 | fine-tuning supervisado | accuracy, F1 por clase |
| **B. Destilación** (headline) | extractor JSON barato | Qwen2.5-3B | QLoRA, maestro = Claude | validez de esquema, F1 de campos, acuerdo con maestro, costo/latencia |
| **C. Embeddings + reranker** | recuperador del RAG | gte-multilingual-base + cross-encoder | MultipleNegativesRankingLoss + negativos duros | NDCG@10, Recall@k antes/después |

La **destilación** es el argumento central: el LLM grande etiqueta datos
(maestro) y un modelo pequeño aprende a replicar la extracción (alumno),
reduciendo costo y latencia en producción manteniendo la calidad — y se mide.

## Despliegue del modelo destilado en Amazon SageMaker

El camino de destilación (camino B) culmina con el modelo pequeño
servido en producción. La integración con SageMaker tiene tres piezas:

1. **Entrenamiento** (`training/distillation/sagemaker_train.py`):
   lanza un Training Job de Hugging Face en una instancia GPU
   gestionada (ml.g5.2xlarge por defecto), con soporte spot para
   ~70% de ahorro. El artefacto queda en S3 y referenciado por
   SageMaker Model Registry.

2. **Despliegue** (`training/distillation/sagemaker_deploy.py`):
   crea un endpoint en tiempo real usando el contenedor oficial
   Hugging Face TGI (Text Generation Inference), que incluye
   batching continuo, paged attention y guided JSON con grammar.

3. **Consumo** (`src/extraction.py::SageMakerExtractor`): cliente
   boto3 `sagemaker-runtime` que invoca el endpoint y devuelve un
   objeto Pydantic validado. Se activa con las variables
   `SAGEMAKER_ENDPOINT_NAME` + `SAGEMAKER_REGION`, integrándose en
   el mismo patrón de factory que el resto del pipeline.

El script `scripts/compare_costs.py` mide latencia p50/p95 y costo
por 1000 documentos entre el LLM online (Groq) y el destilado en
SageMaker, que es el argumento numérico de la destilación.
