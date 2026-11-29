### Calibration 128×128 (metric V1, n = 256 images par ensemble, seed 0, 563 s)

ξ en px (a = 6 px), IC 95 % bootstrap entre crochets ; ≥ / ≤ = censuré. † = ξ marqué non fiable par le garde-fou (FIB, PEN).

| Ensemble | PENR |
|---|---|
| perf | ≥ 128 |
| jit0.025 | ≥ 128 |
| jit0.05 | ≥ 128 |
| jit0.075 | ≤ 32 † |
| jit0.1 | ≤ 32 † |
| vac5 | ≥ 128 |
| jit05_vac5 | ≥ 128 |
| rsa | ≤ 32 † |
| mosaïque D = 2a (12 px) | 33 [32, 33] |
| mosaïque D = 3a (18 px) | 38 [38, 39] |
| mosaïque D = 4a (24 px) | 45 [44, 45] |
| mosaïque D = 6a (36 px) | 69 [67, 72] |
| mosaïque D = 8a (48 px) | 94 [89, 100] |
| mosaïque D = 12a (72 px) | ≥ 128 |
| mosaïque D = 16a (96 px) | ≥ 128 |

| Fenêtres utilisables (px) | 32, 48, 64, 96, 128 |
|---|---|

**Garde-fou :** σ_loc estimé (en a) par inversion de la courbe s_raw(σ).

| Ensemble | PENR |
|---|---|
| perf | ≤ 0.000 |
| jit0.025 | 0.025 |
| jit0.05 | 0.050 |
| jit0.075 | 0.075 |
| jit0.1 | ≥ 0.100 |
| vac5 | ≤ 0.000 |
| jit05_vac5 | 0.050 |
| rsa | ≥ 0.100 |
| mosaic2 | 0.036 |
| mosaic3 | 0.015 |
| mosaic4 | 0.008 |
| mosaic6 | 0.004 |
| mosaic8 | 0.003 |
| mosaic12 | 0.001 |
| mosaic16 | 0.001 |

**Critères, ξ au seuil 1/2 :**

| | PENR |
|---|---|
| P1 ξ croissant en D | ✓ |
| P2 ξ = α·D à ±25 % (D ≥ 16 px) | ✓ α = 1.95, écart max 9 %, 4 pts (+2 censurés) |
| P3 demi-largeur IC ≤ 15 % | ✓ max 6 % |
| P4 parfait, jitter 0,05a, 5 % lacunes censurés | ✓ |
| P5 RSA ≤ L_min | ✓ |
| P6 détection ≥ 99 % | ✓ 100.00 % |
