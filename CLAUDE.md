# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install core dependencies (offline demo, no AWS/GPU needed)
pip install -r requirements.txt

# Install everything (LLM + AWS + graph + training + app)
pip install -e ".[llm,aws,graph,train,app,dev]"

# Generate synthetic documents + ground truth in samples/
python -m data.synthetic.generate --invoices 8 --contracts 4 --reports 3 --bad-invoices 2

# Run full end-to-end demo (generates data if missing)
python -m scripts.run_demo

# Run tests (all offline, no credentials needed)
python -m pytest tests/ -v

# Run a single test file
python -m pytest tests/test_pipeline.py -v

# Interactive Streamlit demo
streamlit run app/streamlit_app.py

# Training (requires GPU + [train] extras)
python -m training.classifier.train --epochs 3
python -m training.distillation.prepare_data        # requires LLM credentials
python -m training.distillation.train --epochs 3
python -m training.embeddings.train --epochs 2 --train-reranker

# Clean generated outputs and samples
make clean
```

## Architecture

The pipeline runs in **two modes with the same interface**. Each layer has a factory function (`get_ocr`, `get_classifier`, `get_extractor`, `get_retriever`, `get_warehouse`) in `src/config.py` that selects the implementation based on environment variables — no code changes needed to switch modes.

| Layer | Offline (default) | Production |
|-------|-------------------|------------|
| OCR | pdfplumber | Amazon Textract |
| Classification | keyword heuristics | fine-tuned xlm-roberta |
| Extraction | rule-based parser | Bedrock/Anthropic tool use or distilled model |
| Embeddings/RAG | TF-IDF | sentence-transformers + reranker + pgvector |
| Warehouse | SQLite (`outputs/warehouse.db`) | Redshift / Postgres |
| Orchestration | Python class (`src/pipeline.py`) | Step Functions + LangGraph |

### Data flow

PDF → OCR (`src/ocr.py`) → Classification (`src/classification.py`) → Extraction (`src/extraction.py`) → PII masking (`src/pii.py`) → 3-level Validation (`src/validation.py`) → Warehouse (`src/warehouse.py`) → RAG indexing (`src/rag.py`) → Agentic Q&A (`src/agent.py`)

Validation has three levels: (a) Pydantic schema/types, (b) business rules, (c) deterministic checks (e.g. subtotal + tax = total). Documents failing validation go to a human review queue (SQS in production).

### Key files

- `src/config.py` — `Settings` dataclass reads all env vars; `SETTINGS` singleton used throughout. The `use_*()` methods control which providers activate.
- `src/pipeline.py` — offline orchestrator; entry point for `run_demo`.
- `src/graph_langgraph.py` — LangGraph sub-loop for extraction/validation/retry with human-in-the-loop (production).
- `schemas/` — Pydantic models for `invoice`, `contract`, `report`. Extend via `SCHEMA_REGISTRY`.
- `eval/scorecard.py` — unified metrics: classification accuracy, schema validity, field-level F1, review queue %, latency p50/p95, cost per 1000 docs.
- `infra/template.yaml` — AWS SAM template: S3 → EventBridge → Step Functions → Textract → Bedrock → validation → load; failures to SQS.

### Training components (`training/`)

Three independent training paths:
- **A. Classifier** (`training/classifier/train.py`): supervised fine-tuning of xlm-roberta for document type classification.
- **B. Distillation** (`training/distillation/`): Claude (teacher) labels data → Qwen2.5-3B (student) trained with QLoRA to emit valid JSON cheaply. This is the headline cost-reduction argument.
- **C. Embeddings** (`training/embeddings/train.py`): bi-encoder (gte-multilingual) + cross-encoder reranker for RAG retrieval.

## Environment variables

See `.env.example` for all variables. Key ones that switch modes:

- `ANTHROPIC_API_KEY` — enables Anthropic extraction
- `AWS_REGION` + `BEDROCK_MODEL_ID` — enables Bedrock extraction and Textract OCR
- `WAREHOUSE_DSN` — postgres/redshift DSN; absence uses SQLite
- `EMBEDDING_MODEL_NAME` — enables sentence-transformers; absence uses TF-IDF
- `DISTILLED_MODEL_PATH` / `CLASSIFIER_MODEL_PATH` — use trained models
- `FORCE_OFFLINE=true` — forces offline mode even if credentials exist
- `MASK_PII=true` (default) — enables PII detection/masking before indexing

## What's verified vs. written-but-untested

The offline pipeline (OCR→classification→extraction→validation→warehouse→RAG→Q&A) and all 7 tests run without credentials. The LLM extraction, AWS paths, training scripts, dense RAG, and LangGraph orchestration are written and structured correctly but require credentials/GPU to execute.
