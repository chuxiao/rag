# Core RAG local development entry points.
# Plan scope: up / down / test (smoke / ingest targets arrive with later tasks).

SHELL := /bin/bash

COMPOSE_DIR := docker

UV := $(shell command -v uv 2>/dev/null)
# Fallback interpreter: prefer the project venv, then system python3.
PY := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: up down test ps logs

up: ## Start the infra stack and wait for health checks
	cd $(COMPOSE_DIR) && docker compose up -d --wait

down: ## Stop the infra stack (named volumes are kept)
	cd $(COMPOSE_DIR) && docker compose down

test: ## Run pytest (ARGS="--skip-infra" skips unreachable infra)
ifeq ($(UV),)
	$(PY) -m pytest $(ARGS)
else
	uv run pytest $(ARGS)
endif

ps: ## Show stack container status
	cd $(COMPOSE_DIR) && docker compose ps

logs: ## Tail stack logs (SERVICE=postgres to filter)
	cd $(COMPOSE_DIR) && docker compose logs -f $(SERVICE)
