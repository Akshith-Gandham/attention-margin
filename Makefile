PY = .venv/Scripts/python -u
RS = results/_rescore
SEEDS = $(shell seq 1000 1019)
T2A = 1.69986 1.79985 1.89984 1.95984 1.99983 2.03983 2.09983 2.19982 2.29981
F3A = 0.8392 0.88857 0.93793 0.96755 0.9873 1.00705 1.03666 1.08603 1.13539

.PHONY: figures lint typecheck test test-slow verify rescore regen reproduce reproduce-steps

lint:
	$(PY) -m ruff check .

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest tests -q -m "not slow"

test-slow:
	$(PY) -m pytest tests -q

figures:
	$(PY) experiments/make_figures.py

verify:
	$(PY) tools/verify_claims.py --strict

rescore:
	mkdir -p $(RS)
	$(PY) experiments/generalization/score_g1.py --inp results/test_g1.json --out $(RS)/g1.json
	$(PY) experiments/generalization/score_over.py --pattern "results/test_over_b4_rho*.json" --out $(RS)/over.json --T 24
	$(PY) experiments/generalization/score_under.py --pattern "results/test_under_b4_rho*.json" --out $(RS)/under.json
	$(PY) experiments/phase_transition/score_zero_signal.py --dir results/phase_test --d 400 --Ts 2 4 6 8 12 16 --out $(RS)/phase400.json
	$(PY) experiments/phase_transition/score_nonzero_signal.py --out $(RS)/f3.json
	$(PY) tools/compare_results.py $(RS)/g1.json results/g1_score.json
	$(PY) tools/compare_results.py $(RS)/over.json results/over_score.json
	$(PY) tools/compare_results.py $(RS)/under.json results/under_score.json
	$(PY) tools/compare_results.py $(RS)/phase400.json results/phase_score_d400.json
	$(PY) tools/compare_results.py $(RS)/f3.json results/phase_score_f3.json

regen:
	mkdir -p $(RS)
	$(PY) experiments/generalization/tune_g1.py --n 48 --T 24 --d 96 --rho 4 --seeds $(SEEDS) --lrs 2.0 --steps 100000 --trace_every 1 --out $(RS)/g1_raw.json
	$(PY) tools/compare_results.py $(RS)/g1_raw.json results/test_g1.json
	$(PY) experiments/phase_transition/phase_scan.py --T 2 --d 400 --rho 0 --alphas $(T2A) --reps 20 --seed0 1000 --workers 8 --out $(RS)/phase_T2.json
	$(PY) tools/compare_results.py $(RS)/phase_T2.json results/phase_test/a0_T2_d400.json --prefix --keys flags n
	$(PY) experiments/phase_transition/phase_scan.py --T 4 --d 400 --rho 0.5 --alphas $(F3A) --reps 20 --seed0 1000 --workers 8 --out $(RS)/phase_f3_T4.json
	$(PY) tools/compare_results.py $(RS)/phase_f3_T4.json results/phase_f3/T4_rho0.5_d400.json --prefix --keys flags n

reproduce-steps: lint typecheck test-slow rescore regen verify

reproduce:
	@bash -c 'start=$$(date +%s); $(MAKE) reproduce-steps && echo "REPRODUCE OK, wall time $$(( $$(date +%s) - start )) s"'

