PY ?= python

.PHONY: test smoke full tables figures clean-smoke

test:            ## unit tests (predicate math, compositor geometry, metrics, models)
	$(PY) -m pytest -q tests

smoke:           ## few-shot end-to-end run (12/3/6 images per class) -> runs/smoke/
	PYTHON=$(PY) bash scripts/run_pipeline.sh smoke

full:            ## full datasets -> features/ results/ paper/ debug/
	PYTHON=$(PY) bash scripts/run_pipeline.sh full

tables:          ## regenerate registry, macros and LaTeX tables from results JSONs
	$(PY) scripts/80_make_tables.py

figures:         ## regenerate paper figures from results JSONs
	$(PY) scripts/81_make_figures.py

clean-smoke:
	rm -rf runs/smoke
