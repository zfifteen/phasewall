# Adaptive PhaseWall v1 Report

## Run Configuration
- date: 2026-02-28 13:24:43
- seeds: 20
- max evals per run: 1000
- dims: [10, 20]
- regimes: ['stationary', 'mixed', 'near50']
- functions: ['sphere', 'rosenbrock', 'rastrigin', 'ellipsoid']

## Performance Summary

| Regime | Function | Dim | Fixed/Vanilla | Adaptive/Fixed | Adaptive/Vanilla | p(A vs F) |
|---|---|---:|---:|---:|---:|---:|
| mixed | ellipsoid | 10 | 0.986 | 0.296 | 0.292 | 0.0004025 |
| mixed | ellipsoid | 20 | 1.007 | 0.559 | 0.563 | 0.0004025 |
| mixed | rastrigin | 10 | 1.238 | 0.583 | 0.721 | 0.1153 |
| mixed | rastrigin | 20 | 1.058 | 0.937 | 0.991 | 0.2632 |
| mixed | rosenbrock | 10 | 1.043 | 0.956 | 0.997 | 0.5034 |
| mixed | rosenbrock | 20 | 1.022 | 0.387 | 0.396 | 4.005e-05 |
| mixed | sphere | 10 | nan | nan | nan | 1 |
| mixed | sphere | 20 | nan | nan | nan | 1 |
| near50 | ellipsoid | 10 | 0.993 | 0.300 | 0.297 | 0.0004025 |
| near50 | ellipsoid | 20 | 1.007 | 0.559 | 0.563 | 0.0004025 |
| near50 | rastrigin | 10 | 0.594 | 0.654 | 0.388 | 0.04139 |
| near50 | rastrigin | 20 | 0.972 | 1.018 | 0.989 | 0.8238 |
| near50 | rosenbrock | 10 | 0.921 | 0.898 | 0.827 | 0.01182 |
| near50 | rosenbrock | 20 | 1.005 | 0.446 | 0.448 | 4.005e-05 |
| near50 | sphere | 10 | nan | nan | nan | 0.04139 |
| near50 | sphere | 20 | nan | nan | nan | 0.002577 |
| stationary | ellipsoid | 10 | 0.900 | 0.300 | 0.270 | 0.0004025 |
| stationary | ellipsoid | 20 | 1.007 | 0.560 | 0.563 | 0.0004025 |
| stationary | rastrigin | 10 | 1.087 | 0.462 | 0.502 | 0.1153 |
| stationary | rastrigin | 20 | 0.951 | 0.936 | 0.890 | 0.5034 |
| stationary | rosenbrock | 10 | 1.021 | 0.919 | 0.939 | 0.2632 |
| stationary | rosenbrock | 20 | 1.033 | 0.391 | 0.404 | 4.005e-05 |
| stationary | sphere | 10 | nan | nan | nan | 0.01182 |
| stationary | sphere | 20 | nan | nan | nan | 0.002577 |

## Plateau Falsification

| Regime | Function | Dim | Pass-rate | q median | Support>=75% |
|---|---|---:|---:|---:|---|
| mixed | ellipsoid | 10 | 0.00% | 0.294 | no |
| mixed | ellipsoid | 20 | 0.00% | 0.378 | no |
| mixed | rastrigin | 10 | 0.00% | 0.294 | no |
| mixed | rastrigin | 20 | 0.00% | 0.378 | no |
| mixed | rosenbrock | 10 | 0.00% | 0.294 | no |
| mixed | rosenbrock | 20 | 0.00% | 0.378 | no |
| mixed | sphere | 10 | 0.00% | 0.294 | no |
| mixed | sphere | 20 | 0.00% | 0.378 | no |
| near50 | ellipsoid | 10 | 0.00% | 0.294 | no |
| near50 | ellipsoid | 20 | 0.00% | 0.378 | no |
| near50 | rastrigin | 10 | 0.00% | 0.294 | no |
| near50 | rastrigin | 20 | 0.00% | 0.378 | no |
| near50 | rosenbrock | 10 | 0.00% | 0.294 | no |
| near50 | rosenbrock | 20 | 0.00% | 0.378 | no |
| near50 | sphere | 10 | 0.00% | 0.294 | no |
| near50 | sphere | 20 | 0.00% | 0.378 | no |
| stationary | ellipsoid | 10 | 0.00% | 0.294 | no |
| stationary | ellipsoid | 20 | 0.00% | 0.378 | no |
| stationary | rastrigin | 10 | 0.00% | 0.294 | no |
| stationary | rastrigin | 20 | 0.00% | 0.378 | no |
| stationary | rosenbrock | 10 | 0.00% | 0.294 | no |
| stationary | rosenbrock | 20 | 0.00% | 0.378 | no |
| stationary | sphere | 10 | 0.00% | 0.294 | no |
| stationary | sphere | 20 | 0.00% | 0.378 | no |

## Plateau Rule
- Plateau p = median(s_t, t>=20)
- Stability q = fraction(|s_t - p| <= 0.08, t>=20)
- Seed passes if q >= 0.8
