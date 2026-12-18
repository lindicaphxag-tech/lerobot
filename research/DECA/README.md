# DECA reference prototype

Pure-Python, CPU-only research prototype. Not a robot safety certification tool.

## Run tests

From this directory:

```bash
python -m unittest -v
```

The current regression suite covers:
- explicit joint-name reordering, sign and offset remapping;
- fail-closed handling of unknown provenance and incompatible frames;
- timestamp monotonicity and bounded same-index trace comparison (no DTW time warping);
- discrete event mismatches;
- classic ddmin and prerequisite-aware deletion.

## Current implementation boundary

Implemented: contract validation, safe joint-vector remapping, trace validation/differencing, deterministic ddmin and dependency-aware greedy reduction.

Not yet implemented: ROS 2 / LeRobot simulator adapters, real robot log ingestion, multi-rate interpolation, physical frame-transform composition, collision semantics, randomized fault-injection benchmark, statistical evaluation.

A passing unit suite validates these primitives only; it does not establish cross-robot generalization or real-world safety.


## CI status

The focused GitHub Actions workflow is installed on the fork default branch and this research branch. Check the PR checks for the exact current head before treating the prototype tests as passing.


## Randomized experiment

Run from this directory:

```bash
python experiments/deca_remap_mc.py
```

The fixed-seed run covers 50,000 randomized joint-order/sign/offset combinations and compares normalized state/action traces. The recorded result is in `experiments/results/remap_monte_carlo.json`: 0 equivalence failures and maximum normalized absolute error 4.44e-16. This is a reference-model property check, not a simulator or physical-robot experiment.
