PYTHON := MPLCONFIGDIR=/tmp/mpl_cache MPLBACKEND=Agg .venv/bin/python
PYTEST := MPLCONFIGDIR=/tmp/mpl_cache MPLBACKEND=Agg .venv/bin/pytest
RUFF := .venv/bin/ruff

.PHONY: setup test check sim e1 e2 e3 report dashboard

setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PYTHON) -r requirements.txt
	uv pip install --python $(PYTHON) -e . --no-build-isolation --no-deps

test:
	$(RUFF) check src tests scripts experiments app
	$(PYTEST) -q

check:
	$(PYTHON) scripts/run_cad_and_checks.py

sim:
	$(PYTHON) scripts/run_simulations.py

e1:
	$(PYTHON) experiments/e1_finetune.py --smoke-test

e2:
	$(PYTHON) experiments/e2_domain_gap.py

e3:
	$(PYTHON) experiments/e3_needle_rl.py --timesteps 250000 --episodes 300 --seeds 0 1 2

report:
	$(PYTHON) scripts/analyze_lab_data.py
	$(PYTHON) scripts/make_manifest.py

dashboard:
	.venv/bin/streamlit run app/dashboard.py
