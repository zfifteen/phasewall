# Adaptive PhaseWall v1 Report

## Run Configuration
- date: 2026-02-28 13:22:19
- seeds: 2
- max evals per run: 200
- dims: [10, 20]
- regimes: ['stationary', 'mixed', 'near50']
- functions: ['sphere', 'rosenbrock', 'rastrigin', 'ellipsoid']

## Performance Summary

| Regime | Function | Dim | Fixed/Vanilla | Adaptive/Fixed | Adaptive/Vanilla | p(A vs F) |
|---|---|---:|---:|---:|---:|---:|
| mixed | ellipsoid | 10 | 0.832 | 0.544 | 0.453 | 0.5 |
| mixed | ellipsoid | 20 | 0.977 | 0.779 | 0.762 | 0.5 |
| mixed | rastrigin | 10 | 0.994 | 0.995 | 0.989 | 1 |
| mixed | rastrigin | 20 | 0.949 | 0.947 | 0.899 | 0.5 |
| mixed | rosenbrock | 10 | 0.910 | 0.608 | 0.553 | 1 |
| mixed | rosenbrock | 20 | 1.585 | 0.427 | 0.677 | 0.5 |
| mixed | sphere | 10 | 0.630 | 0.515 | 0.324 | 1 |
| mixed | sphere | 20 | 0.999 | 0.695 | 0.695 | 0.5 |
| near50 | ellipsoid | 10 | 0.832 | 0.544 | 0.453 | 0.5 |
| near50 | ellipsoid | 20 | 0.977 | 0.779 | 0.762 | 0.5 |
| near50 | rastrigin | 10 | 0.908 | 0.930 | 0.844 | 1 |
| near50 | rastrigin | 20 | 0.997 | 1.000 | 0.997 | nan |
| near50 | rosenbrock | 10 | 1.129 | 0.609 | 0.687 | 1 |
| near50 | rosenbrock | 20 | 1.585 | 0.427 | 0.677 | 0.5 |
| near50 | sphere | 10 | nan | nan | 0.229 | 0.5 |
| near50 | sphere | 20 | 0.892 | 0.825 | 0.736 | 1 |
| stationary | ellipsoid | 10 | 0.832 | 0.544 | 0.453 | 0.5 |
| stationary | ellipsoid | 20 | 0.977 | 0.779 | 0.762 | 0.5 |
| stationary | rastrigin | 10 | 0.995 | 0.946 | 0.942 | 1 |
| stationary | rastrigin | 20 | 0.876 | 0.963 | 0.844 | 0.5 |
| stationary | rosenbrock | 10 | 1.102 | 0.500 | 0.552 | 1 |
| stationary | rosenbrock | 20 | 1.584 | 0.427 | 0.677 | 0.5 |
| stationary | sphere | 10 | nan | nan | 1.324 | 0.5 |
| stationary | sphere | 20 | 1.020 | 0.650 | 0.663 | 0.5 |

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
