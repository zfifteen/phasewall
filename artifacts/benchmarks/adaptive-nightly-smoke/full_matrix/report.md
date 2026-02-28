# Adaptive PhaseWall v1 Report

## Run Configuration
- date: 2026-02-28 13:43:41
- seeds: 1
- max evals per run: 120
- dims: [10, 20]
- regimes: ['stationary', 'mixed', 'near50']
- functions: ['sphere', 'rosenbrock', 'rastrigin', 'ellipsoid']

## Performance Summary

| Regime | Function | Dim | Fixed/Vanilla | Adaptive/Fixed | Adaptive/Vanilla | p(A vs F) |
|---|---|---:|---:|---:|---:|---:|
| mixed | ellipsoid | 10 | 0.767 | 1.000 | 0.767 | nan |
| mixed | ellipsoid | 20 | 1.067 | 1.000 | 1.067 | nan |
| mixed | rastrigin | 10 | 0.981 | 1.000 | 0.981 | nan |
| mixed | rastrigin | 20 | 1.154 | 1.000 | 1.154 | nan |
| mixed | rosenbrock | 10 | 1.272 | 0.638 | 0.812 | 1 |
| mixed | rosenbrock | 20 | 0.344 | 1.000 | 0.344 | nan |
| mixed | sphere | 10 | 8.840 | 0.083 | 0.730 | 1 |
| mixed | sphere | 20 | 1.363 | 0.388 | 0.529 | 1 |
| near50 | ellipsoid | 10 | 0.767 | 1.000 | 0.767 | nan |
| near50 | ellipsoid | 20 | 1.067 | 1.000 | 1.067 | nan |
| near50 | rastrigin | 10 | 0.712 | 1.000 | 0.712 | nan |
| near50 | rastrigin | 20 | 1.048 | 1.000 | 1.048 | nan |
| near50 | rosenbrock | 10 | 1.269 | 0.639 | 0.811 | 1 |
| near50 | rosenbrock | 20 | 0.344 | 1.000 | 0.344 | nan |
| near50 | sphere | 10 | 5.752 | 0.168 | 0.964 | 1 |
| near50 | sphere | 20 | 1.045 | 0.453 | 0.473 | 1 |
| stationary | ellipsoid | 10 | 0.767 | 1.000 | 0.767 | nan |
| stationary | ellipsoid | 20 | 1.067 | 1.000 | 1.067 | nan |
| stationary | rastrigin | 10 | 1.164 | 1.000 | 1.164 | nan |
| stationary | rastrigin | 20 | 1.031 | 1.000 | 1.031 | nan |
| stationary | rosenbrock | 10 | 1.266 | 0.639 | 0.810 | 1 |
| stationary | rosenbrock | 20 | 0.344 | 1.000 | 0.344 | nan |
| stationary | sphere | 10 | 5.984 | 0.450 | 2.693 | 1 |
| stationary | sphere | 20 | 0.906 | 0.668 | 0.605 | 1 |

## Plateau Falsification

| Regime | Function | Dim | Pass-rate | q median | Support>=75% |
|---|---|---:|---:|---:|---|
| mixed | ellipsoid | 10 | 0.00% | 0.000 | no |
| mixed | ellipsoid | 20 | 0.00% | 0.000 | no |
| mixed | rastrigin | 10 | 0.00% | 0.000 | no |
| mixed | rastrigin | 20 | 0.00% | 0.000 | no |
| mixed | rosenbrock | 10 | 0.00% | 0.000 | no |
| mixed | rosenbrock | 20 | 0.00% | 0.000 | no |
| mixed | sphere | 10 | 0.00% | 0.000 | no |
| mixed | sphere | 20 | 0.00% | 0.000 | no |
| near50 | ellipsoid | 10 | 0.00% | 0.000 | no |
| near50 | ellipsoid | 20 | 0.00% | 0.000 | no |
| near50 | rastrigin | 10 | 0.00% | 0.000 | no |
| near50 | rastrigin | 20 | 0.00% | 0.000 | no |
| near50 | rosenbrock | 10 | 0.00% | 0.000 | no |
| near50 | rosenbrock | 20 | 0.00% | 0.000 | no |
| near50 | sphere | 10 | 0.00% | 0.000 | no |
| near50 | sphere | 20 | 0.00% | 0.000 | no |
| stationary | ellipsoid | 10 | 0.00% | 0.000 | no |
| stationary | ellipsoid | 20 | 0.00% | 0.000 | no |
| stationary | rastrigin | 10 | 0.00% | 0.000 | no |
| stationary | rastrigin | 20 | 0.00% | 0.000 | no |
| stationary | rosenbrock | 10 | 0.00% | 0.000 | no |
| stationary | rosenbrock | 20 | 0.00% | 0.000 | no |
| stationary | sphere | 10 | 0.00% | 0.000 | no |
| stationary | sphere | 20 | 0.00% | 0.000 | no |

## Plateau Rule
- Plateau p = median(s_t, t>=20)
- Stability q = fraction(|s_t - p| <= 0.08, t>=20)
- Seed passes if q >= 0.8
