COMPOSE_FILE := p3/docker-compose.yml
RUNTIME_WORKSPACE := .workspace_runtime
SEED_DIR := p1/demo_seed

ASK_MODEL ?= qwen2.5:3b
CODE_MODEL ?= qwen2.5-coder:3b
PORT ?= 8000

.DEFAULT_GOAL := help
.PHONY: help up down p1 p2 p3 pull-models reset-demo logs ps test clean fclean

help:
	@echo "Inception-of-Context (IoC) — Available Make Targets"
	@echo ""
	@echo "  make up           Initialize demo workspace (if needed) & start full stack (p3)"
	@echo "  make p1           Start Part 1 stage (indexer, watcher & Overview/Files UI)"
	@echo "  make p2           Start Part 2 stage (Architect RAG API & Ask/Retrieve UI)"
	@echo "  make p3           Start Part 3 stage (full stack with Patch Loop)"
	@echo "  make pull-models  Pull local Ollama models ($(ASK_MODEL), $(CODE_MODEL))"
	@echo "  make reset-demo   Reset $(RUNTIME_WORKSPACE)/ from $(SEED_DIR)/"
	@echo "  make down         Stop and remove running containers"
	@echo "  make ps           Show container status"
	@echo "  make logs         Follow container logs"
	@echo "  make test         Run automated verification suite"
	@echo "  make clean        Stop containers and remove runtime workspace & temp files"
	@echo "  make fclean       Clean everything including Docker volumes (Ollama & Chroma)"
	@echo ""
	@echo "Overrides: ASK_MODEL=$(ASK_MODEL) CODE_MODEL=$(CODE_MODEL) PORT=$(PORT)"

reset-demo:
	@if [ ! -d "$(SEED_DIR)" ]; then \
		echo "Note: $(SEED_DIR) does not exist yet (created in Task 0.3)."; \
	else \
		rm -rf "$(RUNTIME_WORKSPACE)" && \
		mkdir -p "$(RUNTIME_WORKSPACE)" && \
		cp -a "$(SEED_DIR)/." "$(RUNTIME_WORKSPACE)/" && \
		echo "Initialized $(RUNTIME_WORKSPACE)/ from $(SEED_DIR)/"; \
	fi

$(RUNTIME_WORKSPACE):
	@$(MAKE) reset-demo

up: p3

p1: $(RUNTIME_WORKSPACE)
	IOC_STAGE=p1 ASK_MODEL=$(ASK_MODEL) CODE_MODEL=$(CODE_MODEL) PORT=$(PORT) \
		docker compose -f $(COMPOSE_FILE) up --build -d
	@echo "Part 1 running -> http://localhost:$(PORT)"

p2: $(RUNTIME_WORKSPACE)
	IOC_STAGE=p2 ASK_MODEL=$(ASK_MODEL) CODE_MODEL=$(CODE_MODEL) PORT=$(PORT) \
		docker compose -f $(COMPOSE_FILE) up --build -d
	@echo "Part 2 running -> http://localhost:$(PORT)"

p3: $(RUNTIME_WORKSPACE)
	IOC_STAGE=p3 ASK_MODEL=$(ASK_MODEL) CODE_MODEL=$(CODE_MODEL) PORT=$(PORT) \
		docker compose -f $(COMPOSE_FILE) up --build -d
	@echo "IoC Architect (full stack) running -> http://localhost:$(PORT)"

pull-models:
	docker compose -f $(COMPOSE_FILE) exec ollama ollama pull $(ASK_MODEL)
	@if [ "$(CODE_MODEL)" != "$(ASK_MODEL)" ]; then \
		docker compose -f $(COMPOSE_FILE) exec ollama ollama pull $(CODE_MODEL); \
	fi

down:
	docker compose -f $(COMPOSE_FILE) down --remove-orphans

ps:
	docker compose -f $(COMPOSE_FILE) ps

logs:
	docker compose -f $(COMPOSE_FILE) logs -f

test:
	@if docker compose -f $(COMPOSE_FILE) ps --status running --services 2>/dev/null | grep -q '^architect$$'; then \
		docker compose -f $(COMPOSE_FILE) exec -T architect pytest -v; \
	else \
		pytest -v; \
	fi

clean: down
	rm -rf "$(RUNTIME_WORKSPACE)"
	find . -name '*.ioc.tmp' -delete

fclean: clean
	docker compose -f $(COMPOSE_FILE) down -v --remove-orphans
