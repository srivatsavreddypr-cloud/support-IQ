.PHONY: install train neural test frontend serve snapshot
install:
	python -m pip install -r requirements-training.txt pytest
	cd frontend && npm ci
train:
	python -m ml.train_classical --trials 3
neural:
	python -m ml.train_neural --architecture mlp
	python -m ml.train_neural --architecture textcnn
	python -m ml.train_neural --architecture bilstm
	python -m ml.train_transformer
snapshot:
	python scripts/export_snapshot.py
frontend:
	cd frontend && npm run build
test:
	python -m pytest tests -q
serve:
	python -m uvicorn supportiq.api:app --app-dir backend --host 127.0.0.1 --port 8000
