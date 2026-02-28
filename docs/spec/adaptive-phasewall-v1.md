# Adaptive PhaseWall v1 (Noise-Geography Plateau Controller)

This document records the implemented adaptive PhaseWall variant in the curated `cmaes` snapshot.

## Implemented core

- `vendor/upstream-snapshots/cmaes/cmaes/_cma.py`
  - Runtime setter: `CMA.set_phasewall_strength(...)`
  - Runtime getter: `CMA.get_phasewall_strength()`
  - Per-generation telemetry export:
    - `generation`
    - `z_norms` (raw proposal norms)
    - `outside_mask` (boundary: `||z|| > sqrt(d - 2/3)`)
    - `phasewall_strength`
    - `population_size`, `dim`
  - Telemetry retrieval: `CMA.consume_phasewall_generation_telemetry()`

## Implemented caller-layer adaptive controller

- `vendor/upstream-snapshots/cmaes/examples/adaptive_phasewall_controller.py`
  - `on_generation_start(meta)`
  - `ingest_generation_samples(*, outside_mask, x_eval, fitness_values, r0=None)`
  - `probe_noise(objective_fn, sampled_points=None, max_extra_evals=None)`
  - `update_strength() -> float`
  - `plateau_metrics()`

### Control law

1. Warmup generations `1..20`: strength fixed at `0.4`.
2. Probe every `5` generations (default): up to `4` inside + `4` outside points, `3` extra re-evals each.
3. Estimate zone noise variances `v_in`, `v_out`; occupancy `p_in`, `p_out`.
4. Compute outside-share signal:
   - `s_t = (p_out * v_out) / (p_in * v_in + p_out * v_out + 1e-12)`
5. EMA: `s_hat_t = 0.8 * s_hat_{t-1} + 0.2 * s_t`
6. Near-0.5 taper:
   - `a_t = clip((s_hat_t - 0.5) / 0.1, 0, 1)`
   - `u_t = 0.8 * a_t`
   - `strength_t = clip(strength_{t-1} + 0.6 * (u_t - strength_{t-1}), 0, 0.8)`

## Implemented benchmark harness

- `vendor/upstream-snapshots/cmaes/examples/phasewall_benchmark.py`
  - Arms: `vanilla`, `fixed(0.4)`, `adaptive`
  - Functions: Sphere, Rosenbrock, Rastrigin, Ellipsoid
  - Dimensions: 10D, 20D
  - Regimes: `stationary`, `mixed`, `near50`
  - Paired-seed execution
  - Fixed total eval budget per run, probing overhead included for adaptive runs
  - Plateau falsification metrics:
    - `p = median(s_t, t>=20)`
    - `q = fraction(|s_t - p| <= 0.08, t>=20)`
    - pass iff `q >= 0.8`

### Output artifacts

- `run_rows.csv`
- `telemetry_rows.csv`
- `summary_rows.csv`
- `plateau_rows.csv`
- `report.md`
- Optional PNG plots when matplotlib is available.

## Tests

- `vendor/upstream-snapshots/cmaes/tests/test_phasewall.py`
- `vendor/upstream-snapshots/cmaes/tests/test_phasewall_adaptive.py`

Key validations include:
- zone boundary correctness
- weighted outside-share computation
- near-0.5 taper-to-zero behavior
- runtime strength setter/telemetry flow
- deterministic regression sanity
- no-NaN 100D stability
