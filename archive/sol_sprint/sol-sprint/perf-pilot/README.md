# Stage 2A solver speed pilot

This exploratory pilot is separate from the registered Stage 2A outputs. It does not change or replace any active shard.

## Result

OpenEvolve ran two iterations against a fixed eight-case LP suite (384 and 768 variables; 320 and 2,048 constraints). Both candidates preserved every expected feasible/infeasible status. The original program remained best at 2.969 seconds. Candidate runtimes were 3.041 seconds (0.9999x) and 3.744 seconds (0.8180x), so neither showed a reliable speedup.

A separate local sample with 384 variables and 5,016 constraints took 0.008 seconds to assemble the constraint matrix and 2.818 seconds in `scipy.optimize.linprog`. That sample suggests translating matrix assembly to Rust would have little effect on this workload. It is synthetic and is not a benchmark of the slowest Sol shard.

SciPy delegates LP solving to the compiled HiGHS implementation; the Rust `highs` crate is also a binding to HiGHS. A Rust rewrite is therefore unlikely to accelerate the solver core by itself. The next useful optimization is to profile representative real shard matrices and measure solver methods while requiring identical statuses. Keep those trials separate from registered results.

## Reproduce the pilot

The evaluator requires NumPy and SciPy. OpenEvolve uses the configured Gemini API key and runs two iterations:

```sh
uvx --from openevolve --with numpy --with scipy openevolve-run \
  'random stuff/sol-sprint/perf-pilot/initial_program.py' \
  'random stuff/sol-sprint/perf-pilot/evaluator.py' \
  --config 'random stuff/sol-sprint/perf-pilot/config.yaml' \
  --iterations 2 \
  --output 'random stuff/sol-sprint/perf-pilot/output'
```

The evaluator rejects any candidate that changes a status on the fixed cases. It removes the Gemini key before loading candidate code. The fixed suite is a smoke benchmark, not a substitute for representative E0/E1/E2 matrices.
