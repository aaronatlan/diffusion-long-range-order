### Calibration 64×64 (metric V1, n = 256 images par ensemble, seed 0, 48 s)

ξ en px (a = 6 px), IC 95 % bootstrap entre crochets ; ≥ / ≤ = censuré. † = ξ marqué non fiable par le garde-fou (FIB, PEN).

| Ensemble | TF | TR | FIB | PEN |
|---|---|---|---|---|
| perf | ≥ 64 | ≥ 64 | ≥ 64 | ≥ 64 |
| jit0.025 | ≥ 64 | ≥ 64 | ≥ 64 | ≥ 64 |
| jit0.05 | ≥ 64 | ≥ 64 | ≥ 64 | ≥ 64 |
| jit0.075 | ≥ 64 | ≥ 64 | ≤ 24 † | ≤ 32 † |
| jit0.1 | ≥ 64 | ≥ 64 | ≤ 24 † | ≤ 32 † |
| vac5 | ≥ 64 | ≥ 64 | ≥ 64 | ≥ 64 |
| jit05_vac5 | ≥ 64 | ≥ 64 | ≥ 64 † | ≥ 64 † |
| rsa | ≤ 24 | ≤ 24 | ≤ 24 † | ≤ 32 † |
| mosaïque D = 2a (12 px) | 34 [33, 36] | ≤ 24 | 29 [28, 30] | 42 [41, 43] |
| mosaïque D = 3a (18 px) | ≥ 64 | 29 [28, 30] | 54 [49, 59] | ≥ 64 |
| mosaïque D = 4a (24 px) | ≥ 64 | 42 [40, 45] | ≥ 64 | ≥ 64 |
| mosaïque D = 6a (36 px) | ≥ 64 | ≥ 64 | ≥ 64 | ≥ 64 |
| mosaïque D = 8a (48 px) | ≥ 64 | ≥ 64 | ≥ 64 | ≥ 64 |

| Fenêtres utilisables (px) | 24, 32, 48, 64 | 24, 32, 48, 64 | 24, 32, 48, 64 | 32, 48, 64 |
|---|---|---|---|---|

**Garde-fou :** σ_loc estimé (en a) par inversion de la courbe s_raw(σ).

| Ensemble | TF | TR | FIB | PEN |
|---|---|---|---|---|
| perf | ≤ 0.000 | ≤ 0.000 | ≤ 0.000 | ≤ 0.000 |
| jit0.025 | 0.025 | 0.025 | 0.025 | 0.025 |
| jit0.05 | 0.050 | 0.050 | 0.050 | 0.050 |
| jit0.075 | 0.075 | 0.075 | 0.075 | 0.075 |
| jit0.1 | ≥ 0.100 | ≥ 0.100 | ≥ 0.100 | ≥ 0.100 |
| vac5 | 0.000 | ≤ 0.000 | ≤ 0.000 | ≤ 0.000 |
| jit05_vac5 | 0.050 | 0.049 | 0.050 | 0.050 |
| rsa | ≥ 0.100 | ≥ 0.100 | ≥ 0.100 | ≥ 0.100 |
| mosaic2 | 0.062 | 0.061 | 0.023 | 0.035 |
| mosaic3 | 0.003 | 0.002 | 0.011 | 0.014 |
| mosaic4 | 0.000 | 0.000 | 0.008 | 0.009 |
| mosaic6 | 0.000 | 0.000 | 0.003 | 0.004 |
| mosaic8 | 0.000 | 0.000 | 0.001 | 0.002 |

**ξ au seuil 0.8 (V1, TF et TR) :**

| Ensemble | TF | TR |
|---|---|---|
| perf | ≥ 64 | ≥ 64 |
| jit0.025 | ≥ 64 | ≥ 64 |
| jit0.05 | ≥ 64 | ≥ 64 |
| jit0.075 | ≤ 24 | ≤ 24 |
| jit0.1 | ≤ 24 | ≤ 24 |
| vac5 | ≥ 64 | ≥ 64 |
| jit05_vac5 | ≥ 64 | ≥ 64 |
| rsa | ≤ 24 | ≤ 24 |
| mosaic2 | ≤ 24 | ≤ 24 |
| mosaic3 | ≤ 24 | ≤ 24 |
| mosaic4 | 34 [32, 35] | ≤ 24 |
| mosaic6 | ≥ 64 | 27 [25, 29] |
| mosaic8 | ≥ 64 | 48 [42, 53] |

**Critères, ξ au seuil 1/2 :**

| | TF | TR | FIB | PEN |
|---|---|---|---|---|
| P1 ξ croissant en D | ✓ | ✓ | ✓ | ✓ |
| P2 ξ = α·D à ±25 % (D ≥ 16 px) | ✗ 0 pt mesuré | ✓ α = 1.71, écart max 5 %, 2 pts (+2 censurés) | ✗ 1 pt mesuré | ✗ 0 pt mesuré |
| P3 demi-largeur IC ≤ 15 % | ✓ max 4 % | ✓ max 6 % | ✓ max 9 % | ✓ max 3 % |
| P4 parfait, jitter 0,05a, 5 % lacunes censurés | ✓ | ✓ | ✓ | ✓ |
| P5 RSA ≤ L_min | ✓ | ✓ | ✓ | ✓ |
| P6 détection ≥ 99 % | ✓ 100.00 % | ✓ 100.00 % | ✓ 100.00 % | ✓ 100.00 % |

**Critères, ξ au seuil 0.8 :**

| | TF | TR |
|---|---|---|
| P1 ξ croissant en D | ✓ | ✓ |
| P2 ξ = α·D à ±25 % (D ≥ 16 px) | ✗ 1 pt mesuré | ✓ α = 0.91, écart max 17 %, 2 pts (+2 censurés) |
| P3 demi-largeur IC ≤ 15 % | ✓ max 5 % | ✓ max 12 % |
| P4 parfait, jitter 0,05a, 5 % lacunes censurés | ✓ | ✓ |
| P5 RSA ≤ L_min | ✓ | ✓ |
| P6 détection ≥ 99 % | ✓ 100.00 % | ✓ 100.00 % |
