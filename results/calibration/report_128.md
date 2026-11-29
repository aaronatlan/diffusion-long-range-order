### Calibration 128×128 (metric V1, n = 256 images par ensemble, seed 0, 1167 s)

ξ en px (a = 6 px), IC 95 % bootstrap entre crochets ; ≥ / ≤ = censuré. † = ξ marqué non fiable par le garde-fou (FIB, PEN).

| Ensemble | TF | TR | FIB | PEN |
|---|---|---|---|---|
| perf | ≥ 128 | ≥ 128 | ≥ 128 | ≥ 128 |
| jit0.025 | ≥ 128 | ≥ 128 | ≥ 128 | ≥ 128 |
| jit0.05 | ≥ 128 | ≥ 128 | ≥ 128 | ≥ 128 |
| jit0.075 | ≥ 128 | ≥ 128 | ≤ 24 † | ≤ 32 † |
| jit0.1 | ≥ 128 | ≥ 128 | ≤ 24 † | ≤ 32 † |
| vac5 | ≥ 128 | ≥ 128 | ≥ 128 | ≥ 128 |
| jit05_vac5 | ≥ 128 | ≥ 128 | ≥ 128 | ≥ 128 |
| rsa | ≤ 24 | ≤ 24 | ≤ 24 † | ≤ 32 † |
| mosaïque D = 2a (12 px) | 35 [34, 35] | ≤ 24 | 29 [28, 29] | 44 [43, 44] |
| mosaïque D = 3a (18 px) | 67 [66, 69] | 30 [30, 30] | 55 [53, 56] | 69 [67, 70] |
| mosaïque D = 4a (24 px) | 103 [99, 107] | 41 [40, 41] | 84 [81, 88] | 103 [99, 107] |
| mosaïque D = 6a (36 px) | ≥ 128 | 67 [65, 70] | ≥ 128 | ≥ 128 |
| mosaïque D = 8a (48 px) | ≥ 128 | 94 [89, 99] | ≥ 128 | ≥ 128 |
| mosaïque D = 12a (72 px) | ≥ 128 | ≥ 128 | ≥ 128 | ≥ 128 |
| mosaïque D = 16a (96 px) | ≥ 128 | ≥ 128 | ≥ 128 | ≥ 128 |

| Fenêtres utilisables (px) | 24, 32, 48, 64, 96, 128 | 24, 32, 48, 64, 96, 128 | 24, 32, 48, 64, 96, 128 | 32, 48, 64, 96, 128 |
|---|---|---|---|---|

**Garde-fou :** σ_loc estimé (en a) par inversion de la courbe s_raw(σ).

| Ensemble | TF | TR | FIB | PEN |
|---|---|---|---|---|
| perf | ≤ 0.000 | ≤ 0.000 | ≤ 0.000 | ≤ 0.000 |
| jit0.025 | 0.025 | 0.025 | 0.025 | 0.025 |
| jit0.05 | 0.050 | 0.050 | 0.050 | 0.050 |
| jit0.075 | 0.075 | 0.075 | 0.075 | 0.075 |
| jit0.1 | ≥ 0.100 | ≥ 0.100 | ≥ 0.100 | ≥ 0.100 |
| vac5 | 0.000 | 0.000 | ≤ 0.000 | ≤ 0.000 |
| jit05_vac5 | 0.050 | 0.050 | 0.050 | 0.050 |
| rsa | ≥ 0.100 | ≥ 0.100 | ≥ 0.100 | ≥ 0.100 |
| mosaic2 | 0.062 | 0.064 | 0.025 | 0.036 |
| mosaic3 | 0.003 | 0.003 | 0.011 | 0.015 |
| mosaic4 | 0.000 | 0.000 | 0.008 | 0.009 |
| mosaic6 | 0.000 | 0.000 | 0.004 | 0.004 |
| mosaic8 | 0.000 | 0.000 | 0.002 | 0.003 |
| mosaic12 | 0.000 | 0.000 | 0.001 | 0.001 |
| mosaic16 | 0.000 | 0.000 | 0.000 | 0.001 |

**ξ au seuil 0.8 (V1, TF et TR) :**

| Ensemble | TF | TR |
|---|---|---|
| perf | ≥ 128 | ≥ 128 |
| jit0.025 | ≥ 128 | ≥ 128 |
| jit0.05 | ≥ 128 | ≥ 128 |
| jit0.075 | ≤ 24 | ≤ 24 |
| jit0.1 | ≤ 24 | ≤ 24 |
| vac5 | ≥ 128 | ≥ 128 |
| jit05_vac5 | ≥ 128 | ≥ 128 |
| rsa | ≤ 24 | ≤ 24 |
| mosaic2 | ≤ 24 | ≤ 24 |
| mosaic3 | ≤ 24 | ≤ 24 |
| mosaic4 | 34 [33, 34] | ≤ 24 |
| mosaic6 | 65 [62, 67] | ≤ 24 |
| mosaic8 | 91 [86, 98] | 34 [33, 35] |
| mosaic12 | ≥ 128 | 62 [58, 66] |
| mosaic16 | ≥ 128 | 113 [101, 128] |

**Critères, ξ au seuil 1/2 :**

| | TF | TR | FIB | PEN |
|---|---|---|---|---|
| P1 ξ croissant en D | ✓ | ✓ | ✓ | ✓ |
| P2 ξ = α·D à ±25 % (D ≥ 16 px) | ✓ α = 4.09, écart max 9 %, 2 pts (+4 censurés) | ✓ α = 1.87, écart max 11 %, 4 pts (+2 censurés) | ✓ α = 3.34, écart max 9 %, 2 pts (+4 censurés) | ✓ α = 4.12, écart max 7 %, 2 pts (+4 censurés) |
| P3 demi-largeur IC ≤ 15 % | ✓ max 4 % | ✓ max 6 % | ✓ max 4 % | ✓ max 4 % |
| P4 parfait, jitter 0,05a, 5 % lacunes censurés | ✓ | ✓ | ✓ | ✓ |
| P5 RSA ≤ L_min | ✓ | ✓ | ✓ | ✓ |
| P6 détection ≥ 99 % | ✓ 100.00 % | ✓ 100.00 % | ✓ 100.00 % | ✓ 100.00 % |

**Critères, ξ au seuil 0.8 :**

| | TF | TR |
|---|---|---|
| P1 ξ croissant en D | ✓ | ✓ |
| P2 ξ = α·D à ±25 % (D ≥ 16 px) | ✓ α = 1.80, écart max 22 %, 3 pts (+3 censurés) | ✗ α = 1.02, écart max 30 %, 3 pts (+3 censurés) |
| P3 demi-largeur IC ≤ 15 % | ✓ max 6 % | ✓ max 12 % |
| P4 parfait, jitter 0,05a, 5 % lacunes censurés | ✓ | ✓ |
| P5 RSA ≤ L_min | ✓ | ✓ |
| P6 détection ≥ 99 % | ✓ 100.00 % | ✓ 100.00 % |
