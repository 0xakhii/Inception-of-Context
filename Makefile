COMPOSE_FILE := p3/docker-compose.yml
BONUS_COMPOSE_FILE := bonus/docker-compose.yml
RUNTIME_WORKSPACE := .workspace_runtime
SEED_DIR := p1/demo_seed

ASK_MODEL ?= qwen2.5:3b
CODE_MODEL ?= qwen2.5-coder:3b
MAX_LOADED_MODELS ?= 1
OLLAMA_NUM_THREAD ?= 10
PORT ?= 8000

COMPOSE_ENV := ASK_MODEL=$(ASK_MODEL) CODE_MODEL=$(CODE_MODEL) MAX_LOADED_MODELS=$(MAX_LOADED_MODELS) OLLAMA_NUM_THREAD=$(OLLAMA_NUM_THREAD) PORT=$(PORT)

.DEFAULT_GOAL := help
.PHONY: help up down p1 p2 p3 bonus bonus-down bonus-logs pull-models reset-demo logs ps test clean fclean

help:
	@echo "Inception-of-Context (IoC) — Available Make Targets"
	@echo ""
	@echo "  make up           Initialize demo workspace (if needed) & start full stack (p3)"
	@echo "  make p1           Start Part 1 stage (indexer, watcher & Overview/Files UI)"
	@echo "  make p2           Start Part 2 stage (Architect RAG API & Ask/Retrieve UI)"
	@echo "  make p3           Start Part 3 stage (full stack with Patch Loop)"
	@echo "  make bonus        Start Bonus stack (p1+p2+p3+bonus with demo-target & crash-watcher)"
	@echo "  make bonus-down   Stop and remove Bonus stack containers"
	@echo "  make bonus-logs   Follow Bonus stack container logs"
	@echo "  make pull-models  Pull local Ollama models ($(ASK_MODEL), $(CODE_MODEL))"
	@echo "  make reset-demo   Reset $(RUNTIME_WORKSPACE)/ from $(SEED_DIR)/"
	@echo "  make down         Stop and remove running containers"
	@echo "  make ps           Show container status"
	@echo "  make logs         Follow container logs"
	@echo "  make test         Run automated verification suite"
	@echo "  make clean        Stop containers and remove runtime workspace & temp files"
	@echo "  make fclean       Clean everything including Docker volumes (Ollama & Chroma)"
	@echo ""
	@echo "Overrides: $(COMPOSE_ENV)"

reset-demo:
	@if [ ! -d "$(SEED_DIR)" ]; then \
		echo "Note: $(SEED_DIR) does not exist yet (created in Task 0.3)."; \
	else \
		mkdir -p "$(RUNTIME_WORKSPACE)" && \
		(find "$(RUNTIME_WORKSPACE)" -mindepth 1 -maxdepth 1 -exec rm -rf {} + 2>/dev/null || \
			docker run --rm --entrypoint sh -v "$(CURDIR):/repo" p3-architect:latest -c "find /repo/$(RUNTIME_WORKSPACE) -mindepth 1 -maxdepth 1 -exec rm -rf {} +") && \
		cp -a "$(SEED_DIR)/." "$(RUNTIME_WORKSPACE)/" && \
		echo "Initialized $(RUNTIME_WORKSPACE)/ from $(SEED_DIR)/"; \
	fi

$(RUNTIME_WORKSPACE):
	@$(MAKE) reset-demo

up: p3

p1: $(RUNTIME_WORKSPACE)
	IOC_STAGE=p1 $(COMPOSE_ENV) docker compose -f $(COMPOSE_FILE) up --build -d
	@echo "Part 1 running -> http://localhost:$(PORT)"

p2: $(RUNTIME_WORKSPACE)
	IOC_STAGE=p2 $(COMPOSE_ENV) docker compose -f $(COMPOSE_FILE) up --build -d
	@$(MAKE) _ensure-ask-model
	@echo "Part 2 running -> http://localhost:$(PORT)"

p3: $(RUNTIME_WORKSPACE)
	IOC_STAGE=p3 $(COMPOSE_ENV) docker compose -f $(COMPOSE_FILE) up --build -d
	@$(MAKE) _ensure-ask-model _ensure-code-model
	@echo "IoC Architect (full stack) running -> http://localhost:$(PORT)"

bonus: $(RUNTIME_WORKSPACE)
	IOC_STAGE=bonus $(COMPOSE_ENV) docker compose -f $(BONUS_COMPOSE_FILE) up --build -d
	@$(MAKE) COMPOSE_FILE=$(BONUS_COMPOSE_FILE) _ensure-ask-model _ensure-code-model
	@echo "IoC Architect (Bonus stack) running -> http://localhost:$(PORT)"

bonus-down:
	docker compose -f $(BONUS_COMPOSE_FILE) down --remove-orphans

bonus-logs:
	docker compose -f $(BONUS_COMPOSE_FILE) logs -f

_ensure-ask-model:
	@MODELS=$$(docker compose -f $(COMPOSE_FILE) exec -T ollama ollama list | awk 'NR>1 {print $$1}'); \
	echo "$$MODELS" | grep -Fxq "$(ASK_MODEL)" || echo "$$MODELS" | grep -Fxq "$(ASK_MODEL):latest" || { \
		echo "Pulling local model $(ASK_MODEL) into Ollama volume..."; \
		docker compose -f $(COMPOSE_FILE) exec -T ollama ollama pull $(ASK_MODEL); \
	}

_ensure-code-model:
	@MODELS=$$(docker compose -f $(COMPOSE_FILE) exec -T ollama ollama list | awk 'NR>1 {print $$1}'); \
	echo "$$MODELS" | grep -Fxq "$(CODE_MODEL)" || echo "$$MODELS" | grep -Fxq "$(CODE_MODEL):latest" || { \
		echo "Pulling local model $(CODE_MODEL) into Ollama volume..."; \
		docker compose -f $(COMPOSE_FILE) exec -T ollama ollama pull $(CODE_MODEL); \
	}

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
		docker compose -f $(COMPOSE_FILE) exec -T architect pytest -v --ignore=/app/p1/demo_seed; \
	elif [ -f "$(BONUS_COMPOSE_FILE)" ] && docker compose -f $(BONUS_COMPOSE_FILE) ps --status running --services 2>/dev/null | grep -q '^architect$$'; then \
		docker compose -f $(BONUS_COMPOSE_FILE) exec -T architect pytest -v --ignore=/app/p1/demo_seed; \
	else \
		set -- -v "$(CURDIR)/p1:/app/p1:ro" -v "$(CURDIR)/p2:/app/p2:ro" -v "$(CURDIR)/p3:/app/p3:ro"; \
		if [ -d "$(CURDIR)/bonus" ]; then set -- "$$@" -v "$(CURDIR)/bonus:/app/bonus:ro"; fi; \
		docker run --rm --entrypoint pytest "$$@" p3-architect:latest -v --ignore=/app/p1/demo_seed; \
	fi

clean: down
	rm -rf "$(RUNTIME_WORKSPACE)" 2>/dev/null || \
		docker run --rm --entrypoint sh -v "$(CURDIR):/repo" p3-architect:latest -c "rm -rf /repo/$(RUNTIME_WORKSPACE)"
	find . -name '*.ioc.tmp' -delete

fclean: clean
	docker compose -f $(COMPOSE_FILE) down -v --remove-orphans
