"""Exact-status and runtime evaluator for candidate feasibility solvers."""

import os
import runpy
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


@lru_cache(maxsize=1)
def cases():
    rng = np.random.default_rng(20261219)
    output = []
    for dimension, rows in ((384, 320), (384, 2048), (768, 320), (768, 2048)):
        direction = rng.normal(size=dimension)
        direction /= np.linalg.norm(direction)
        feasible = rng.normal(size=(rows, dimension)) + 8.0 * direction
        assert np.min(feasible @ direction) > 1.0
        output.append(feasible)

        impossible = rng.normal(size=(rows, dimension))
        impossible[0] = direction
        impossible[1] = -direction
        output.append(impossible)
    return output


def reference(A):
    result = linprog(
        np.zeros(A.shape[1]),
        A_ub=-A,
        b_ub=-np.ones(A.shape[0]),
        bounds=[(None, None)] * A.shape[1],
        method="highs-ipm",
    )
    return int(result.status)


def evaluate(program_path):
    # Candidate code does not need model credentials during evaluation.
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("OPENAI_API_KEY", None)
    candidate = runpy.run_path(str(Path(program_path)))['feasible']
    matrices = cases()

    expected = [reference(A) for A in matrices]
    assert expected == [0, 2] * 4

    start = time.perf_counter()
    try:
        observed = [int(candidate(A)) for A in matrices]
    except Exception as exc:  # noqa: BLE001 - score candidate failures instead of aborting evolution
        return {"combined_score": 0.0, "exact": 0.0, "error": repr(exc)}
    elapsed = time.perf_counter() - start
    exact = observed == expected
    if not exact:
        return {"combined_score": 0.0, "exact": 0.0, "elapsed_seconds": elapsed}

    reference_elapsed = 0.0
    for A in matrices:
        start = time.perf_counter()
        reference(A)
        reference_elapsed += time.perf_counter() - start
    speedup = reference_elapsed / elapsed
    return {
        "combined_score": min(1.0, speedup),
        "exact": 1.0,
        "speedup": speedup,
        "elapsed_seconds": elapsed,
    }
