.PHONY: setup setup-ml test lint fmt typecheck ci gpu-check

setup:
	uv sync

# PyTorch, NVIDIA PhysicsNeMo and scikit-learn for the surrogates (several GB of CUDA wheels).
setup-ml:
	uv sync --extra ml

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

# Strict type check of the package, tests, studies and scripts ([tool.pyright] in pyproject.toml).
# scripts/gpu_check.py imports torch, so this needs `make setup-ml` first; CI does not run it.
typecheck:
	uvx pyright@1.1.414

ci: lint test

# One Transolver forward and backward pass on the GPU. Prints versions, timings and memory as JSON.
gpu-check:
	uv run --extra ml python scripts/gpu_check.py
