# Core RAG local development entry points.
# Plan scope: up / down / test (smoke / ingest targets arrive with later tasks).

SHELL := /bin/bash

COMPOSE_DIR := docker

UV := $(shell command -v uv 2>/dev/null)
# Fallback interpreter: prefer the project venv, then system python3.
PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

# Ingest knobs (Task 6): BATCH files per batch; PATHS default = sample corpus.
# EMBED_SVC_BASE / RERANK_SVC_BASE / OLLAMA_BASE are overridden to the
# host-published ports — the settings.py defaults target in-compose service
# names, which do not resolve on the host (same discipline as
# tests/test_ingest.py).
BATCH ?= 200
PATHS ?= data/samples
EMBED_SVC_HOST ?= http://127.0.0.1:8001
RERANK_SVC_HOST ?= http://127.0.0.1:8003
OLLAMA_HOST ?= http://127.0.0.1:11434
HF_ENDPOINT ?= https://hf-mirror.com

.PHONY: up down test ingest api samples smoke reconcile ps logs

up: ## Start the infra stack and wait for health checks (removes pre-split model-svc)
	cd $(COMPOSE_DIR) && docker compose up -d --wait --remove-orphans

down: ## Stop the infra stack (named volumes are kept; removes pre-split model-svc)
	cd $(COMPOSE_DIR) && docker compose down --remove-orphans

test: ## Run pytest (ARGS="--skip-infra" skips unreachable infra)
ifeq ($(UV),)
	$(PY) -m pytest $(ARGS)
else
	uv run pytest $(ARGS)
endif

ingest: ## Ingest docs into PG+Milvus+MinIO (make ingest BATCH=200 PATHS=data/samples)
# Exit code is honest: the sample corpus contains malformed.bin, which the
# format router rejects by design -> the CLI exits 1 and make reports the
# error AFTER the batch completed and printed its summary.
	EMBED_SVC_BASE=$(EMBED_SVC_HOST) OLLAMA_BASE=$(OLLAMA_HOST) HF_ENDPOINT=$(HF_ENDPOINT) \
	$(PY) -m services.ingest.cli --batch $(BATCH) --paths $(PATHS)

api: ## Run the rag_api query service (uvicorn services.rag_api.app:app, port 8002)
	EMBED_SVC_BASE=$(EMBED_SVC_HOST) RERANK_SVC_BASE=$(RERANK_SVC_HOST) \
	OLLAMA_BASE=$(OLLAMA_HOST) \
	$(PY) -m uvicorn services.rag_api.app:app --host 127.0.0.1 --port 8002

samples: ## (Re)generate the data/samples corpus deterministically
	$(PY) scripts/gen_samples.py

smoke: ## End-to-end smoke: ingest -> cited answer -> delete -> unreachable (plan acceptance #2)
	EMBED_SVC_BASE=$(EMBED_SVC_HOST) RERANK_SVC_BASE=$(RERANK_SVC_HOST) \
	OLLAMA_BASE=$(OLLAMA_HOST) \
	$(PY) scripts/smoke.py

reconcile: ## Run the admin reconciliation job (per-target class-1/class-2 counts; exit 1 on error)
	$(PY) -m services.admin.reconcile

ps: ## Show stack container status
	cd $(COMPOSE_DIR) && docker compose ps

logs: ## Tail stack logs (SERVICE=postgres to filter)
	cd $(COMPOSE_DIR) && docker compose logs -f $(SERVICE)
