PY = .venv/Scripts/python -u

.PHONY: lint typecheck test test-slow verify charts rescore replicate reproduce

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest tests -q -m "not slow"

test-slow:
	$(PY) -m pytest tests -q

verify:
	$(PY) scripts/verify_claims.py

charts:
	$(PY) scripts/15_charts.py

rescore:
	$(PY) scripts/02_score_g1.py --inp results/test_g1.json --out results/_rescore_g1.json
	$(PY) scripts/06_score_over.py --pattern "results/test_over_b4_rho*.json" --out results/_rescore_over.json --T 24
	$(PY) scripts/07_score_under.py --pattern "results/test_under_b4_rho*.json" --out results/_rescore_under.json
	$(PY) scripts/10_score_phase.py --dir results/phase_test --d 400 --Ts 2 4 6 8 12 16 --out results/_rescore_phase400.json
	$(PY) scripts/12_score_f3.py --out results/_rescore_f3.json

replicate:
	$(PY) scripts/16_replicate.py

reproduce: lint typecheck test-slow rescore replicate verify charts
