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

Not yet implemented: ROS 2 adapters, real robot log ingestion, multi-rate interpolation, physical frame-transform composition, collision semantics, statistical evaluation. A synthetic fault-injection benchmark and a LeRobot PushT trajectory fault-injection experiment are included below.

A passing unit suite validates these primitives only; it does not establish cross-robot generalization or real-world safety.


## CI status

The focused GitHub Actions workflow is installed on the fork default branch and this research branch. Check the PR checks for the exact current head before treating the prototype tests as passing.


## Randomized experiment

Run from this directory:

```bash
python experiments/deca_remap_mc.py
```

The fixed-seed run covers 50,000 randomized joint-order/sign/offset combinations and compares normalized state/action traces. The recorded result is in `experiments/results/remap_monte_carlo.json`: 0 equivalence failures and maximum normalized absolute error 4.44e-16. This is a reference-model property check, not a simulator or physical-robot experiment.


## Fault-injection experiments (2026-12-18)

Two new experiments are included (both CPU, standard library + gymnasium/gym_pusht):

1. `experiments/fault_injection.py` — synthetic 4-joint trajectories (60 steps), A/B contracts with random joint order, sign and offset conventions, 80 trials per fault type: clean, sign_flip, offset_step, scale_deg, joint_swap, time_shift, event_delay, drop_event, truncate, tiny_noise. Results in `experiments/results/results_fault_injection.json`.
   - clean: DECA false-positive 0%; raw RMSE / DTW / bounded-time raw 100% false-positive (legit re-encoding flagged).
   - all semantic/time/event faults: DECA detection 100%; paired raw RMSE detects 0% for time_shift, event_delay, drop_event, truncate (state delta 0).
   - tiny_noise (1e-8): DECA equivalent (within tolerance).
2. `experiments/pusht_fault_injection.py` — real PushT simulator trajectories (gym_pusht, 20 episodes x 60 steps, 5-dim state, 2-dim action padded to 5). Same fault types and baselines; results in `experiments/results/results_pusht_fault_injection.json` (Windows) and `results_pusht_fault_injection_remote.json` (Linux: DECA verdicts identical; only paired-RMSE medians differ due to random episodes).

Scope: PushT is a 2-D pushing simulation, not ROS 2, not a robot log, not physical hardware. The quantile thresholds (1e-3 for raw RMSE) are our choices.
