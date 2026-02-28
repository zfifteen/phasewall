# Adaptive PhaseWall Test Strategy (Runtime-Focused)

## Tier 1: Fast CI runtime suite

Run inside:

`vendor/upstream-snapshots/cmaes`

Command:

```bash
python -m pytest tests/test_phasewall.py tests/test_phasewall_adaptive.py -q
```

Coverage focus:

- callback pickling safety (`phasewall_telemetry_callback` non-serialized)
- telemetry packet consistency per generation
- controller outside-mask ingestion path
- probe budget clamping
- benchmark smoke execution via public API path
- graceful execution without SciPy/Matplotlib
- checkpoint/resume runtime stability
- bounded-search resampling telemetry stability

## Tier 2: Nightly/manual production matrix

Command:

```bash
python examples/phasewall_runtime_nightly.py \
  --output-dir results/adaptive_phasewall_nightly \
  --seeds 20 \
  --max-evals 1000
```

This runs:

1. Full benchmark matrix (`phasewall_benchmark.py`) with defaults.
2. Checkpoint/resume test with callback set.
3. High-dimensional adaptive stability checks (50D/100D).
4. Bounded-search telemetry/resampling stability checks.

Artifacts:

- `results/adaptive_phasewall_nightly/full_matrix/*`
- `results/adaptive_phasewall_nightly/runtime_checks.json`
