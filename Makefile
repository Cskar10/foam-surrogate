.PHONY: setup setup-ml test lint fmt typecheck ci gpu-check naca0012 palmo timing dataset-summary \
	plots surrogates camber demo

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
# scripts/gpu_check.py imports torch, the plot scripts matplotlib and the dataset's design scipy, so
# this needs `uv sync --extra ml --group plots --group design` first; CI does not run it.
typecheck:
	uvx pyright@1.1.414

ci: lint test

# One Transolver forward and backward pass on the GPU. Prints versions, timings and memory as JSON.
gpu-check:
	uv run --extra ml python scripts/gpu_check.py

# The NACA 0012 check from the committed runs (no solver): foam-verify's report on each grid
# study, the Mach 0.15 lift factor, the comparison with NASA TMR and its figure. foam-verify
# exits 1 for a study that is not a clean pass; only 2, bad input, stops the loop.
naca0012:
	for s in alpha00 alpha10 alpha15 tmr/alpha00 tmr/alpha10 tmr/alpha15; do \
		uv run foam-verify report studies/naca0012/$$s --output studies/naca0012/$$s \
			|| test $$? -eq 1 || exit 1; \
	done
	uv run python studies/naca0012/compressibility.py summary
	uv run python studies/naca0012/check.py
	uv run --group plots python studies/naca0012/plot.py

# The comparison with NASA's PALMO from the committed runs (no solver): each case's study.toml,
# then studies/palmo/comparison.{json,md} and its README.
palmo:
	uv run python studies/palmo/compare.py

# The timing study from the committed runs (no solver): the stop rule's figures for five cases,
# the throughput test and the dataset size, into studies/timing/timings.{json,md} and its README.
timing:
	uv run python studies/timing/generate.py summary

# The dataset's counts in words (summary.md and its README) from the committed manifests, no
# solver output needed.
dataset-summary:
	uv run python studies/dataset/generate.py summary

# S0 and S1 fitted as prereg.md fixes them, from the training and validation cases alone: their
# parameters, their validation predictions and the trust gate's thresholds (the [ml] extra; minutes
# on the CPU).
surrogates:
	uv run --extra ml python studies/surrogates/fit.py

# The camber study's numbers from its committed run (no solver): results.json, results.md and the
# block of its README; before the run, the block alone, saying so.
camber:
	uv run python studies/camber/answer.py

# The demo page's data (demo/data/) from committed files: S0-thin's kernels, scaling, gate,
# training cases and band coverage, and every verified case (studies/demo/README.md). The pressure
# panel's come from files outside git: studies/demo/pressure.py.
demo:
	uv run python studies/demo/export.py

# The figures of the studies (the plots group: matplotlib), from their committed results.
plots:
	uv run --group plots python studies/naca0012/plot.py
	uv run --group plots python studies/dataset/plot.py
	uv run --group plots python studies/surrogates/headline.py
	uv run --group plots python studies/camber/figure.py
	uv run --group plots python studies/camber/families.py
