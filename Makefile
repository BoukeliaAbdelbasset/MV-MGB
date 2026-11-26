PYTHON ?= python3

.PHONY: help install test benchmarks visuals demo predict eval train quick all clean

help:
	@echo "MV-MGB Standalone Repository Targets:"
	@echo "  make install     Install requirements and editable package"
	@echo "  make test        Run unit tests and SSOT invariant checks"
	@echo "  make benchmarks  Verify SSOT invariants, export CSV/MD results, and regenerate figures/tables"
	@echo "  make visuals     Regenerate generated/ LaTeX tables & visualizations/ 600 DPI figures"
	@echo "  make demo        Run CLI inference + Option A calibrated triage (tau_accept=0.90) on demo FASTA"
	@echo "  make predict     Run prediction pipeline (./run_predict.sh)"
	@echo "  make eval        Evaluate model on Dataset 1 held-out split (./run_evaluate.sh)"
	@echo "  make train       Train calibrated Seed-42 model on Dataset 1 (./run_training.sh)"
	@echo "  make quick       Fast end-to-end verification (< 30s)"
	@echo "  make all         Complete end-to-end pipeline"
	@echo "  make clean       Remove Python caches and temporary build files"

install:
	pip install -r requirements.txt
	pip install -e .

test:
	./run_tests.sh

benchmarks:
	./run_benchmarks.sh --verify

visuals:
	./run_benchmarks.sh --visuals

demo:
	./run_predict.sh --demo

predict:
	./run_predict.sh

eval:
	./run_evaluate.sh

train:
	./run_training.sh

quick:
	./run_all.sh --quick

all:
	./run_all.sh

clean:
	rm -rf __pycache__ src/__pycache__ src/views/__pycache__ src/models/__pycache__ tests/__pycache__ scripts/__pycache__ scripts/phase2/__pycache__
	rm -rf *.egg-info build dist .pytest_cache
