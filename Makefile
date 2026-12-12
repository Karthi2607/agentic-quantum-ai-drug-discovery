# ══════════════════════════════════════════════════════════════════════════════
# Makefile — Quantum-AI Drug Discovery Platform
# Usage: make <target>
# ══════════════════════════════════════════════════════════════════════════════

.PHONY: help setup up down logs health shell-api shell-worker \
        init-db train test lint format worker

help:
	@echo ""
	@echo "  Quantum-AI Drug Discovery — Dev Commands"
	@echo "  ─────────────────────────────────────────"
	@echo "  make setup       Copy .env.example → .env (edit before use)"
	@echo "  make up          Start all services (docker compose up -d)"
	@echo "  make down        Stop all services"
	@echo "  make logs        Tail logs from all services"
	@echo "  make init-db     Create tables + first admin user"
	@echo "  make health      Hit /health and pretty-print the result"
	@echo "  make train       Train the GNN model"
	@echo "  make test        Run pytest suite"
	@echo "  make lint        Run Ruff linter"
	@echo "  make format      Run Ruff formatter"
	@echo "  make shell-api   Open bash inside the running API container"
	@echo "  make shell-worker Open bash inside the running worker container"
	@echo "  make worker      Start Arq worker locally (outside Docker)"
	@echo ""

# ── Environment ───────────────────────────────────────────────────────────────

setup:
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo "✓ .env created from .env.example"; \
		echo "  → Generate JWT_SECRET: python -c \"import secrets; print(secrets.token_hex(32))\""; \
		echo "  → Fill in ANTHROPIC_API_KEY and all passwords before running make up"; \
	else \
		echo ".env already exists — not overwritten"; \
	fi

# ── Docker ────────────────────────────────────────────────────────────────────

up:
	docker compose up -d
	@echo "✓ All services started"
	@echo "  API:      http://localhost:8000/docs"
	@echo "  Health:   http://localhost:8000/health"
	@echo "  MLflow:   http://localhost:5000"
	@echo "  Neo4j:    http://localhost:7474"
	@echo "  Grafana:  http://localhost:3001"

down:
	docker compose down
	@echo "✓ All services stopped"

logs:
	docker compose logs -f --tail=100

logs-api:
	docker compose logs -f backend

logs-worker:
	docker compose logs -f worker

shell-api:
	docker compose exec backend bash

shell-worker:
	docker compose exec worker bash

# ── Database ──────────────────────────────────────────────────────────────────

init-db:
	@echo "Initialising database..."
	cd backend && python scripts/init_db.py

# ── Health ────────────────────────────────────────────────────────────────────

health:
	@curl -s http://localhost:8000/health | python3 -m json.tool

health-ready:
	@curl -s http://localhost:8000/health/ready | python3 -m json.tool

# ── Training ──────────────────────────────────────────────────────────────────

train:
	@echo "Starting GNN training..."
	cd backend && python ml_core/train.py

# ── Worker (local dev without Docker) ────────────────────────────────────────

worker:
	@echo "Starting Arq worker locally..."
	cd backend && python -m workers.worker

# ── Tests ─────────────────────────────────────────────────────────────────────

test:
	cd backend && pytest tests/ -v --tb=short --cov=. --cov-report=term-missing

test-fast:
	cd backend && pytest tests/ -v --tb=short -x -q

test-auth:
	cd backend && pytest tests/test_auth.py -v

test-health:
	cd backend && pytest tests/test_health.py -v

# ── Code quality ──────────────────────────────────────────────────────────────

lint:
	cd backend && ruff check . --fix

format:
	cd backend && ruff format .

typecheck:
	cd backend && mypy . --ignore-missing-imports

# ── Clean ─────────────────────────────────────────────────────────────────────

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	@echo "✓ Python cache cleared"

clean-db:
	docker compose down -v
	@echo "✓ All Docker volumes removed (data wiped)"

seed-demo:
	@echo "Seeding demo pipeline runs..."
	docker compose exec backend python scripts/demo_data.py

# ── Research scripts ──────────────────────────────────────────────────────────

case-study:
	@echo "Running EGFR/NSCLC case study..."
	cd backend && python ../scripts/run_case_study.py --compare

ablation:
	@echo "Running ablation study (3 seeds × 6 conditions)..."
	cd backend && python ../scripts/run_ablation.py --seeds 42 123 456

plots:
	@echo "Generating all IEEE figures..."
	cd backend && python ../scripts/plot_results.py --all

benchmark:
	@echo "Running full benchmark suite..."
	cd backend && python ../scripts/benchmark.py

# ── Demo mode toggle ──────────────────────────────────────────────────────────

demo-on:
	@sed -i 's/^DEMO_MODE=.*/DEMO_MODE=true/'  .env
	@echo "✓ Demo mode ON  — pipeline returns pre-cached results instantly"

demo-off:
	@sed -i 's/^DEMO_MODE=.*/DEMO_MODE=false/' .env
	@echo "✓ Demo mode OFF — pipeline runs live computation"

# ── Full research run (for IEEE submission) ───────────────────────────────────

research-run:
	@echo "Full research pipeline for IEEE submission..."
	make case-study
	make ablation
	make plots
	@echo "✅ All research outputs in results/ and results/figures/"

# ── Data pipeline ─────────────────────────────────────────────────────────────

download-data:
	@echo "Downloading ChEMBL + DeepChem training data..."
	docker compose exec backend python -m scripts.download_data

download-fast:
	@echo "Downloading ChEMBL only (skip DeepChem)..."
	docker compose exec backend python -m scripts.download_data --skip-deepchem --skip-pdb

# ── GNN training ──────────────────────────────────────────────────────────────

train-gnn:
	@echo "Training GNN on Tox21 + ESOL (100 epochs)..."
	docker compose exec backend python -m models.gnn.train --dataset tox21 --epochs 100

train-quick:
	@echo "Quick GNN training (20 epochs for testing)..."
	docker compose exec backend python -m models.gnn.train --dataset esol --epochs 20 --no-mlflow

# ── Full research pipeline ────────────────────────────────────────────────────

run-benchmark:
	@echo "Running full 6-condition benchmark..."
	docker compose exec backend python -m scripts.run_benchmark --seeds 42 123 456

# Updated research-run to include new scripts
full-research:
	make download-fast
	make train-quick
	make run-benchmark
	make case-study
	make ablation
	make plots
	@echo "✅ All research outputs ready for IEEE submission"

# ── GNN-specific test targets ─────────────────────────────────────────────────

test-preprocessing:
	cd backend && pytest tests/test_preprocessing.py -v --tb=short

test-gnn:
	cd backend && pytest tests/test_gnn_predict.py tests/test_gnn_dataset.py -v --tb=short

test-all:
	cd backend && pytest tests/ -v --tb=short --ignore=tests/__pycache__

# ── GNN training quick commands ───────────────────────────────────────────────

train-local:
	@echo "Training GNN locally (no Docker)..."
	cd backend && python -m models.gnn.train --dataset esol --epochs 20 --no-mlflow

predict-test:
	@echo "Test GNN prediction on sample molecules..."
	cd backend && python -c "
from models.gnn.predict import GNNPredictor
p = GNNPredictor()
for smi in ['CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O']:
    r = p.predict(smi)
    print(f'{smi[:20]:<22} tox={r[\"toxicity\"]:.3f}  DL={r[\"drug_likeness\"]:.3f}  method={r[\"method\"]}')
"
