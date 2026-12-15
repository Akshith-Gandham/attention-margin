PY = .venv/Scripts/python -u
RS = results/_rescore
SEEDS = $(shell seq 1000 1019)
T2A = 1.69986 1.79985 1.89984 1.95984 1.99983 2.03983 2.09983 2.19982 2.29981
F3A = 0.8392 0.88857 0.93793 0.96755 0.9873 1.00705 1.03666 1.08603 1.13539

.PHONY: lint typecheck test test-slow verify charts rescore regen reproduce reproduce-steps wiki

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest tests -q -m "not slow"

test-slow:
	$(PY) -m pytest tests -q

verify:
	$(PY) scripts/verify_claims.py --strict

charts:
	$(PY) scripts/15_charts.py

rescore:
	mkdir -p $(RS)
	$(PY) scripts/02_score_g1.py --inp results/test_g1.json --out $(RS)/g1.json
	$(PY) scripts/06_score_over.py --pattern "results/test_over_b4_rho*.json" --out $(RS)/over.json --T 24
	$(PY) scripts/07_score_under.py --pattern "results/test_under_b4_rho*.json" --out $(RS)/under.json
	$(PY) scripts/10_score_phase.py --dir results/phase_test --d 400 --Ts 2 4 6 8 12 16 --out $(RS)/phase400.json
	$(PY) scripts/12_score_f3.py --out $(RS)/f3.json
	$(PY) scripts/19_compare.py $(RS)/g1.json results/g1_score.json
	$(PY) scripts/19_compare.py $(RS)/over.json results/over_score.json
	$(PY) scripts/19_compare.py $(RS)/under.json results/under_score.json
	$(PY) scripts/19_compare.py $(RS)/phase400.json results/phase_score_d400.json
	$(PY) scripts/19_compare.py $(RS)/f3.json results/phase_score_f3.json

regen:
	mkdir -p $(RS)
	$(PY) scripts/01_tune_g1.py --n 48 --T 24 --d 96 --rho 4 --seeds $(SEEDS) --lrs 2.0 --steps 100000 --trace_every 1 --out $(RS)/g1_raw.json
	$(PY) scripts/19_compare.py $(RS)/g1_raw.json results/test_g1.json
	$(PY) scripts/08_phase_l1.py --T 2 --d 400 --rho 0 --alphas $(T2A) --reps 20 --seed0 1000 --workers 8 --out $(RS)/phase_T2.json
	$(PY) scripts/19_compare.py $(RS)/phase_T2.json results/phase_test/a0_T2_d400.json --prefix --keys flags n
	$(PY) scripts/08_phase_l1.py --T 4 --d 400 --rho 0.5 --alphas $(F3A) --reps 20 --seed0 1000 --workers 8 --out $(RS)/phase_f3_T4.json
	$(PY) scripts/19_compare.py $(RS)/phase_f3_T4.json results/phase_f3/T4_rho0.5_d400.json --prefix --keys flags n
	@if [ -f data/MANIFEST.json ]; then \
	  $(PY) scripts/14_stage2b.py --stage test --chosen results/stage2b_dev.json --out $(RS)/stage2b.json && \
	  $(PY) scripts/19_compare.py $(RS)/stage2b.json results/stage2b_test.json; \
	else echo "SKIP stage2b regeneration: data/ not present (run scripts/13_fetch_data.py, needs yfinance and network)"; fi

reproduce-steps: lint typecheck test-slow rescore regen verify charts

reproduce:
	@bash -c 'start=$$(date +%s); $(MAKE) reproduce-steps && echo "REPRODUCE OK, wall time $$(( $$(date +%s) - start )) s"'

# Mirror docs/THEORY_NOTES.md to the repo wiki (its own tab on GitHub).
wiki:
	bash scripts/sync_wiki.sh
