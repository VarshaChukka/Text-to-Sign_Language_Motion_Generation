# =============================================================================
# SignMotionAI — Makefile
# Common development commands. Designed for Linux / macOS / WSL / Colab.
# Windows users: run the commands inside each target directly in PowerShell.
# =============================================================================

.PHONY: help install install-dev lint format type-check test test-cov \
        clean tensorboard pre-commit-install pre-commit-run

# --- Variables ---------------------------------------------------------------
PYTHON     := python
PIP        := pip
PYTEST     := pytest
BLACK      := black
ISORT      := isort
FLAKE8     := flake8
MYPY       := mypy
SRC_DIRS   := src tests

# --- Default target ----------------------------------------------------------
help:  ## Show this help message
	@echo ""
	@echo "SignMotionAI — Development Commands"
	@echo "======================================"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'
	@echo ""

# --- Installation ------------------------------------------------------------
install:  ## Install production dependencies
	$(PIP) install -r requirements.txt

install-dev:  ## Install all dependencies including dev tools
	$(PIP) install -r requirements-dev.txt
	$(MAKE) pre-commit-install

# --- Code Quality ------------------------------------------------------------
format:  ## Auto-format code with black and isort
	$(BLACK) $(SRC_DIRS)
	$(ISORT) $(SRC_DIRS)

lint:  ## Run all linters (flake8, black check, isort check)
	$(BLACK) --check $(SRC_DIRS)
	$(ISORT) --check-only $(SRC_DIRS)
	$(FLAKE8) $(SRC_DIRS) --max-line-length=100 --extend-ignore=E203,W503

type-check:  ## Run mypy static type checker
	$(MYPY) src/

# --- Testing -----------------------------------------------------------------
test:  ## Run all unit tests
	$(PYTEST) tests/ -m "not slow and not gpu" -v

test-cov:  ## Run tests with coverage report
	$(PYTEST) tests/ -m "not slow and not gpu" \
		--cov=src \
		--cov-report=term-missing \
		--cov-report=html:outputs/coverage \
		-v
	@echo ""
	@echo "HTML coverage report: outputs/coverage/index.html"

test-all:  ## Run ALL tests including slow and GPU tests
	$(PYTEST) tests/ -v

# --- Monitoring --------------------------------------------------------------
tensorboard:  ## Launch TensorBoard server
	tensorboard --logdir logs/tensorboard --port 6006 --bind_all

# --- Git Hooks ---------------------------------------------------------------
pre-commit-install:  ## Install pre-commit hooks
	pre-commit install
	pre-commit install --hook-type commit-msg

pre-commit-run:  ## Run pre-commit hooks on all files
	pre-commit run --all-files

# --- Housekeeping ------------------------------------------------------------
clean:  ## Remove build artifacts, caches, and temp files
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf outputs/coverage htmlcov dist build
	@echo "✓ Clean complete."
