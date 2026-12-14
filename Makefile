PY = .venv/Scripts/python -u

.PHONY: lint typecheck test test-slow verify reproduce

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

reproduce: lint typecheck test-slow verify
