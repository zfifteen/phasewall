# PhaseWall Deliverable Bundle

This repository is a handoff bundle for the PhaseWall CMA-ES workstream. It includes specs, patches, benchmark evidence, and curated upstream snapshots.

## Current Status (2026-02-28)

- Adaptive PhaseWall v1 is implemented in the vendored `cmaes` snapshot, including runtime-adjustable strength, per-generation telemetry export, and caller-layer adaptive control.
- Adaptive benchmarks and runtime hardening outputs are committed under `artifacts/benchmarks/`.
- Runtime hardening checks in `artifacts/benchmarks/adaptive-nightly-smoke/runtime_checks.json` show pass conditions for checkpoint/resume callback handling, bounded-resampling telemetry stability, and no NaNs in 50D/100D stress checks.
- Published adaptive reports currently do not satisfy the plateau falsification support rule (`q >= 0.8` with >= 75% seed support). Current report artifacts show support below threshold.
- Local verification on February 28, 2026: `python3 -m pytest tests/test_phasewall.py tests/test_phasewall_adaptive.py -q` returned `30 passed`.

## What Is Implemented

- `vendor/upstream-snapshots/cmaes/cmaes/_cma.py`
  - `CMA.set_phasewall_strength(...)`
  - `CMA.get_phasewall_strength()`
  - `CMA.consume_phasewall_generation_telemetry()`
- `vendor/upstream-snapshots/cmaes/examples/adaptive_phasewall_controller.py`
  - `AdaptivePhaseWallController.on_generation_start(...)`
  - `AdaptivePhaseWallController.ingest_generation_samples(...)`
  - `AdaptivePhaseWallController.probe_noise(...)`
  - `AdaptivePhaseWallController.update_strength()`
  - `AdaptivePhaseWallController.plateau_metrics()`
- `vendor/upstream-snapshots/cmaes/examples/phasewall_benchmark.py`
  - Paired-seed benchmark harness for `vanilla`, `fixed`, and `adaptive` arms.
  - Writes `run_rows.csv`, `telemetry_rows.csv`, `summary_rows.csv`, `plateau_rows.csv`, and `report.md`.
- `vendor/upstream-snapshots/cmaes/examples/phasewall_runtime_nightly.py`
  - Runs full matrix benchmark plus runtime safety checks and writes `runtime_checks.json`.

## How To Run

Run from `vendor/upstream-snapshots/cmaes`.

### Fast runtime test suite

```bash
python3 -m pytest tests/test_phasewall.py tests/test_phasewall_adaptive.py -q
```

### Benchmark matrix

```bash
python3 examples/phasewall_benchmark.py \
  --output-dir results/adaptive_phasewall_benchmark \
  --seeds 20 \
  --max-evals 1000
```

### Nightly runtime checks (full matrix + runtime safety)

```bash
python3 examples/phasewall_runtime_nightly.py \
  --output-dir results/adaptive_phasewall_nightly \
  --seeds 20 \
  --max-evals 1000
```

## Where Results Live

- Canonical benchmark bundle:
  - `artifacts/benchmarks/canonical-2026-02-28/`
  - `artifacts/benchmarks/canonical-2026-02-28/metadata.json`
- Adaptive benchmark sets:
  - `artifacts/benchmarks/adaptive-v1-2026-02-28/`
  - `artifacts/benchmarks/adaptive-v1-2026-02-28-runtime-hardened/`
  - `artifacts/benchmarks/adaptive-smoke/`
  - `artifacts/benchmarks/adaptive-smoke-quiet/`
  - `artifacts/benchmarks/adaptive-nightly-smoke/`
  - `artifacts/benchmarks/adaptive-nightly-smoke/runtime_checks.json`
- Deliverable package:
  - `artifacts/packages/phasewall-deliverables-2026-02-28.tar.gz`

## Docs and Specs

- [docs/index.md](docs/index.md)
- [docs/spec/phasewall-tech-spec-v2.1.md](docs/spec/phasewall-tech-spec-v2.1.md)
- [docs/spec/adaptive-phasewall-v1.md](docs/spec/adaptive-phasewall-v1.md)
- [docs/notes/phasewall-developer-note-v2.1.md](docs/notes/phasewall-developer-note-v2.1.md)
- [docs/notes/adaptive-phasewall-test-strategy.md](docs/notes/adaptive-phasewall-test-strategy.md)
- [docs/playbooks/phasewall-sandbox-playbook-v2.1.md](docs/playbooks/phasewall-sandbox-playbook-v2.1.md)

## Patches and Snapshot Scope

- Patch apply metadata: [patches/manifest.yaml](patches/manifest.yaml)
- Combined patch: [patches/combined/phasewall-all.patch](patches/combined/phasewall-all.patch)
- Split patches:
  - [patches/cmaes/phasewall-cmaes.patch](patches/cmaes/phasewall-cmaes.patch)
  - [patches/optuna/phasewall-optuna.patch](patches/optuna/phasewall-optuna.patch)
- Curated snapshot manifests:
  - [vendor/upstream-snapshots/cmaes/SNAPSHOT.md](vendor/upstream-snapshots/cmaes/SNAPSHOT.md)
  - [vendor/upstream-snapshots/optuna/SNAPSHOT.md](vendor/upstream-snapshots/optuna/SNAPSHOT.md)

## Repository Layout and Validator Caveat

- `docs/`: specs, notes, and playbooks.
- `patches/`: combined/split patches plus checksum manifest.
- `artifacts/`: canonical and adaptive benchmark outputs plus packaged deliverable archive.
- `vendor/upstream-snapshots/`: curated upstream file snapshots for `cmaes` and `optuna`.
- `tooling/validate_repo_layout.sh`: legacy canonical layout/integrity check.

Important caveat: `tooling/validate_repo_layout.sh` is currently tuned for the original canonical bundle assumptions. It does not yet account for the expanded adaptive snapshot layout (for example, added adaptive example/test files) and currently fails on this repository state.

## Background (Brief)

PhaseWall applies radial-aware damping to Gaussian proposals in whitened coordinates using:

`scale = 1 - strength * max(0, 1 - r0 / ||z_raw||)`

where `z_raw` is the undamped standardized proposal and `r0` is the chi-median radius boundary. Adaptive v1 keeps the same ask/tell interface, estimates outer-zone noise share with stratified probes, smooths with EMA, applies a near-0.5 taper gate, and updates `phasewall_strength` online within configured clamps.
