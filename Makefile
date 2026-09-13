# Self-documenting: `make` or `make help` lists every target with its ## comment.
.DEFAULT_GOAL := help
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

PYTHON  := uv run python
PYTEST  := uv run pytest
RUFF    := uv run ruff
MYPY    := uv run mypy

OLLAMA_URL   ?= http://localhost:11434
OLLAMA_MODEL ?= llama3.2:1b
PART         ?= part-01

# LibreOffice needs a writable profile directory and refuses to share one
# between concurrent runs, so every conversion gets its own under build/.
BUILD    := build-artifacts

.PHONY: help
help:  ## Show this help
	@grep -hE '^[a-zA-Z0-9_.-]+:.*?## ' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# --- environment -------------------------------------------------------------

.PHONY: setup
setup:  ## Create the venv, install everything, install git hooks, seed .env
	uv sync --all-extras --group dev --group notebooks
	uv run pre-commit install
	$(MAKE) fonts
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example")
	@echo "ready. next: make up && make health"

.PHONY: up
up:  ## Start Ollama in docker and pull the small model
	docker compose up -d ollama
	@echo "waiting for ollama..."
	@for i in $$(seq 1 30); do \
		curl -sf $(OLLAMA_URL)/api/version >/dev/null && break || sleep 1; \
	done
	docker compose exec -T ollama ollama pull $(OLLAMA_MODEL)

.PHONY: down
down:  ## Stop the local stack
	docker compose down

.PHONY: health
health:  ## Probe the configured path (and Ollama directly)
	@printf 'ollama: '; curl -sf $(OLLAMA_URL)/api/version || echo 'unreachable — try `make up`'
	@echo
	@$(PYTHON) -m fsllm.cli health

# --- quality -----------------------------------------------------------------

.PHONY: test
test:  ## Run the test suite (keyless — uses the offline fake path)
	FSLLM_PATH=fake $(PYTEST)

.PHONY: cov
cov:  ## Run the suite with a coverage report
	FSLLM_PATH=fake $(PYTEST) --cov --cov-report=term-missing

.PHONY: lint
lint:  ## Lint and check formatting
	$(RUFF) check .
	$(RUFF) format --check .

.PHONY: fmt
fmt:  ## Autoformat and autofix
	$(RUFF) format .
	$(RUFF) check --fix .

.PHONY: types
types:  ## Type-check with mypy (strict)
	$(MYPY)

.PHONY: grade
grade:  ## Grade PART's exercise against your starter.py (red until you finish)
	@FSLLM_PATH=fake FSLLM_EXERCISE_MODULE=starter \
		$(PYTEST) parts/$(PART)/exercise --import-mode=importlib -q

.PHONY: grade-solution
grade-solution:  ## Grade every exercise against its solution.py — CI runs this
	@shopt -s nullglob; failed=0; \
	for dir in parts/part-*/exercise; do \
		echo "grading $$dir"; \
		FSLLM_PATH=fake FSLLM_EXERCISE_MODULE=solution \
			$(PYTEST) "$$dir" --import-mode=importlib -q || failed=1; \
	done; exit $$failed

.PHONY: check
check: lint types test grade-solution  ## Everything CI runs, except notebooks

WEB := parts/part-31-user-facing/capstone/web

.PHONY: web
web:  ## Type-check, test and rebuild Part 31's TypeScript front end; fail if dist/ is stale (needs Node 24)
	cd $(WEB) && npm ci --no-audit --no-fund
	cd $(WEB) && npx tsc -p tsconfig.json --noEmit
	cd $(WEB) && npm test
	cd $(WEB) && npx tsc -p tsconfig.json
	git diff --exit-code -- $(WEB)/dist

# --- notebooks ---------------------------------------------------------------

.PHONY: notebooks
notebooks:  ## Execute every notebook in place, committing its outputs
	@# An unexecuted notebook teaches nothing offline, so outputs are the artifact.
	FSLLM_PATH=fake uv run jupyter nbconvert \
		--to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=600 \
		$$(find parts -name '*.ipynb' -not -path '*/.ipynb_checkpoints/*')

.PHONY: notebooks-check
notebooks-check:  ## Execute notebooks to a temp copy — fails CI if any errors
	FSLLM_PATH=fake uv run jupyter nbconvert \
		--to notebook --execute --output-dir=$(BUILD)/nb \
		--ExecutePreprocessor.timeout=600 \
		$$(find parts -name '*.ipynb' -not -path '*/.ipynb_checkpoints/*')

# --- artifacts ---------------------------------------------------------------
# Chapter and slide documents carry the Cognimata brand — logo, palette and
# DM Sans — from docs/brand/brand.toml. See tools/build_docs.py.

.PHONY: fonts
fonts:  ## Install the vendored DM Sans weights for this user (needed for branded PDFs)
	@mkdir -p $${XDG_DATA_HOME:-$$HOME/.local/share}/fonts/cognimata
	@cp assets/brand/fonts/*.ttf $${XDG_DATA_HOME:-$$HOME/.local/share}/fonts/cognimata/
	@fc-cache -f >/dev/null 2>&1 || true
	@fc-list : family | grep -q "DM Sans" \
		&& echo "DM Sans installed" \
		|| echo "WARNING: DM Sans not visible to fontconfig — PDFs will be substituted, not branded"

.PHONY: chapter
chapter:  ## Build PART's chapter Markdown into a branded PDF
	@$(PYTHON) tools/build_docs.py chapter $(PART)

.PHONY: slides
slides:  ## Build PART's slide Markdown into a branded PPTX (and a PDF preview)
	@$(PYTHON) tools/build_docs.py slides $(PART)

.PHONY: artifacts
artifacts: chapter slides  ## Build both documents for PART (default: part-01)

.PHONY: qa
qa:  ## Rebuild every document and check it for overflow, lost text and fonts
	@$(PYTHON) tools/qa_docs.py

.PHONY: templates
templates:  ## Regenerate the branded pandoc reference documents from brand.toml
	@$(PYTHON) tools/build_docs.py templates

.PHONY: clean
clean:  ## Remove build output and tool caches
	rm -rf $(BUILD) .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
