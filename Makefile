.PHONY: install install-all data demo test app clean train-classifier prep-distill train-distill train-embeddings sm-train sm-deploy sm-compare

# Instala solo el núcleo (corre la demo offline sin AWS/GPU)
install:
	pip install -r requirements.txt

# Instala todo (LLM + AWS + grafo + entrenamiento + app)
install-all:
	pip install -e ".[llm,aws,graph,train,app,dev]"

# Genera documentos sintéticos + ground_truth en samples/
data:
	python -m data.synthetic.generate --invoices 8 --contracts 4 --reports 3 --bad-invoices 2

# Corre el pipeline end-to-end (genera datos si faltan)
demo:
	python -m scripts.run_demo

# Tests (offline)
test:
	python -m pytest tests/ -v

# Demo interactiva
app:
	streamlit run app/streamlit_app.py

# --- Entrenamiento (requiere GPU + extras [train]) ---
train-classifier:
	python -m training.classifier.train --epochs 3

prep-distill:
	python -m training.distillation.prepare_data

train-distill:
	python -m training.distillation.train --epochs 3

train-embeddings:
	python -m training.embeddings.train --epochs 2 --train-reranker

# --- SageMaker (requiere credenciales AWS) ---
sm-train:
	python -m training.distillation.sagemaker_train --use-spot

sm-deploy:
	python -m training.distillation.sagemaker_deploy \
		--model-data $${MODEL_DATA} --endpoint-name doc-intel-distilled

sm-compare:
	python -m scripts.compare_costs

clean:
	rm -rf outputs/*.db outputs/*.json outputs/classifier outputs/distilled-extractor outputs/embeddings
	rm -f samples/*.pdf samples/ground_truth.json
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
