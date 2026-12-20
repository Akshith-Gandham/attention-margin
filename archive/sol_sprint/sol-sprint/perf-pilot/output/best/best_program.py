"""Candidate LP-status function for an isolated solver-speed pilot."""

import numpy as np
from scipy.optimize import linprog


# EVOLVE-BLOCK-START
def feasible(A: np.ndarray) -> int:
    result = linprog(
        np.zeros(A.shape[1]),
        A_ub=-A,
        b_ub=-np.ones(A.shape[0]),
        bounds=[(None, None)] * A.shape[1],
        method="highs-ipm",
    )
    return int(result.status)
# EVOLVE-BLOCK-END
