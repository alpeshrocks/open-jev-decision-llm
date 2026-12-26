.PHONY: setup lint typecheck test check demo baselines train bench report results hybrid ollama

setup:  ## install Python dependencies
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

demo:  ## offline demo: parallel star-attention decision pass + permutation check + RLCD comparison
	uv run open-jev demo

baselines:  ## run TF-IDF/Logistic baseline on frozen test splits
	uv run open-jev baselines

train:  ## run full multi-seed Open-Jev + RLCD vs SFT vs GRPO vs TempScale experiment suite
	uv run python scripts/run_experiments.py

bench:  ## run parallel-K vs sequential-K inference and option-permutation stress benchmarks
	uv run open-jev bench-parallel

report:  ## rebuild results/RESULTS.md and README tables from raw result artifacts
	uv run python scripts/report.py

results: baselines train bench report  ## regenerate all results and tables end to end

hybrid:  ## evaluate System-1 -> System-2 hybrid escalation Pareto frontier from checkpoints
	uv run open-jev bench-hybrid

ollama:  ## optional local Ollama autoregressive JSON comparison (requires running Ollama)
	uv run open-jev ollama --model llama3.2:latest --split balanced --limit 60 --perm-examples 12
