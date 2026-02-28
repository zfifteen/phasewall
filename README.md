# Adaptive PhaseWall: Controlling Stable Noise Geography in Gaussian Proposals

Gaussian evolution strategies such as CMA-ES rely on proposals drawn from a multivariate normal distribution whose mean and covariance are adapted during the search. After the initial adaptation phase (typically within the first 10–20 generations), a consistent structural feature emerges in whitened coordinates: the fraction of total fitness-evaluation noise contributed by samples in the outer radial shell becomes nearly constant and remains stable for the remainder of the run.

This “stable noise geography” arises because the standardized proposal vector **z = Σ⁻¹/² (x − μ)** is always distributed as **z ∼ 𝒩(0, I)** regardless of how the covariance Σ continues to adapt. Any radial boundary defined in this frame — for example, the χ_d median **r₀ ≈ √(d − 2/3)** that splits proposal mass exactly 50/50 — therefore partitions noise contributions in a way that is invariant under further linear transformations of the proposal. The resulting outer-zone noise share is a fixed representation artifact of the Gaussian basis itself, analogous to the Gibbs constant in Fourier series.

### PhaseWall: Radial-Aware Damping

PhaseWall applies soft inward scaling to proposals that fall outside the χ-median radius:

`scale = 1 − strength × max(0, 1 − r₀ / ‖z_raw‖)`

where **z_raw** is the undamped standardized proposal. The damping occurs before fitness evaluation, while the ask/tell interface and selection statistics remain unchanged. The original default strength of 0.4 was chosen empirically; it works well whenever noise is disproportionately concentrated in the outer half of the proposal distribution.

### Adaptive PhaseWall v1

Adaptive PhaseWall v1 adds a live controller that adjusts damping strength from the measured outer-zone noise share:

- **Zone definition**: Samples are labeled “outside” if ‖z_raw‖ > r₀.
- **Noise-share estimation**: Every 5 generations, stratified probes (up to 4 candidates per zone) are re-evaluated 3 extra times. Per-zone variances are weighted by actual generation occupancy to compute the outside-share signal s_t.
- **Controller**: EMA smoothing of ŝ_t, a near-0.5 taper gate that reduces strength when the split is balanced, and a proportional update law with hard clamps [0.0, 0.8]. Warmup uses fixed strength 0.4 for the first 20 generations.

All objective-dependent probing stays in the caller layer (benchmark harness or Optuna sampler). The core CMA-ES library requires only lightweight telemetry hooks (per-sample ‖z_raw‖ and zone labels) and a runtime setter for `phasewall_strength`.

### Novel Contributions

This work is the first to:
- Identify and prove the invariance of radial noise fractions under covariance adaptation in Gaussian proposals.
- Intervene specifically at the theoretical χ-median mass boundary in standardized coordinates.
- Use the stabilized outer-zone noise share as a first-class online diagnostic and control signal.
- Ship with a pre-registered falsification test: after generation 20, the outside share must remain within ±0.08 of its median value for at least 80 % of subsequent generations (≥75 % of seeds passing per benchmark).

### Broader Context and Applicability

The same Gaussian proposals appear throughout stochastic optimization — adaptive MCMC, Gaussian policies in reinforcement learning, noisy Bayesian optimization, and industrial black-box problems. The stable noise geography perspective provides a unified way to measure and mitigate tail costs that are otherwise treated as irreducible or random. Adaptive PhaseWall demonstrates how to close the loop: turn the invariant into a measurable signal and use it to dynamically tune proposal behavior when noise regimes shift during a run.

### Implementation and Next Steps

The full specification, telemetry schema, controller pseudocode, unit tests, and benchmark plan are available at:

**https://github.com/zfifteen/phasewall**

Fixed-strength PhaseWall is already usable as a drop-in patch. Adaptive v1 is under active implementation; early benchmark results on noisy Sphere, Rosenbrock, Rastrigin, and high-conditioned Ellipsoid (stationary and mixed noise regimes) will be posted in the coming days.

If you run CMA-ES or similar methods on noisy or non-stationary objectives, the radial noise monitor alone can be valuable for diagnosis. Feedback on observed plateaus, mixed-regime behavior, or integration experience is welcome.

# PhaseWall Deliverable Bundle

This repository is organized as a handoff bundle for the PhaseWall CMA-ES workstream. It separates specs, patches, benchmark evidence, and vendored upstream snapshots.

## Read docs

- [docs/index.md](docs/index.md)
- [docs/spec/phasewall-tech-spec-v2.1.md](docs/spec/phasewall-tech-spec-v2.1.md)
- [docs/spec/adaptive-phasewall-v1.md](docs/spec/adaptive-phasewall-v1.md)
- [docs/notes/phasewall-developer-note-v2.1.md](docs/notes/phasewall-developer-note-v2.1.md)
- [docs/playbooks/phasewall-sandbox-playbook-v2.1.md](docs/playbooks/phasewall-sandbox-playbook-v2.1.md)

## Apply patches

Patch metadata, checksums, and apply order are in [patches/manifest.yaml](patches/manifest.yaml).

- Combined patch: [patches/combined/phasewall-all.patch](patches/combined/phasewall-all.patch)
- Split patches:
  - [patches/cmaes/phasewall-cmaes.patch](patches/cmaes/phasewall-cmaes.patch)
  - [patches/optuna/phasewall-optuna.patch](patches/optuna/phasewall-optuna.patch)

## Inspect benchmark evidence

- Canonical benchmark set: `artifacts/benchmarks/canonical-2026-02-28/`
- Benchmark metadata: `artifacts/benchmarks/canonical-2026-02-28/metadata.json`
- Deliverable package: `artifacts/packages/phasewall-deliverables-2026-02-28.tar.gz`

## Repository layout

- `docs/` - technical spec, reviewer notes, and execution playbook
- `patches/` - combined and split patches with checksum manifest
- `artifacts/` - canonical benchmark outputs and packaged deliverable archive
- `vendor/upstream-snapshots/` - minimal upstream file snapshots touched by this work
- `tooling/validate_repo_layout.sh` - layout and integrity validator
