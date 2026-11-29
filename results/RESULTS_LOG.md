# Journal des résultats

Une section par version : ce qui change, réglages, commande exacte, tableaux. On ne supprime jamais d'anciens chiffres.


## V0 (27/11) : calibration de la mesure de ξ, point G1

**Ce qui change :** première version de l'estimateur (cohérence de Bragg fenêtrée, normalisée entre cristal parfait et RSA, fenêtres utilisables si C_parfait − C_RSA ≥ 0,2) et garde-fou de précision locale (σ_loc, médiane des écarts des distances de paires aux distances idéales, calibrée par famille ; seuil = 0,05a, appliqué à FIB et PEN).

**Réglages :** 256 images par ensemble (autant que pour un modèle), pipeline complet points → image uint8 → détection, bootstrap de 1000 tirages sur les images, seed 0, code au commit f404685 + modifications de ce commit (hash enregistré dans results/calibration/*.json).

**Commandes :**
```
python scripts/calibrate_metric.py --size 64 --n 256 --seed 0
python scripts/calibrate_metric.py --size 128 --n 256 --seed 0
```

**Verdict G1 :** P1 à P6 passent pour les quatre familles en 128 (P2 avec seulement 2 points mesurés pour TF, FIB et PEN). En 64, tout passe sauf P2, non testable sauf pour TR (les mosaïques saturent la boîte). Profils r(L) : results/calibration/profiles_{64,128}.png.

### Calibration 128×128 (metric V0, n = 256 images par ensemble, seed 0, 1225 s)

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

**Critères :**

| | TF | TR | FIB | PEN |
|---|---|---|---|---|
| P1 ξ croissant en D | ✓ | ✓ | ✓ | ✓ |
| P2 ξ = α·D à ±25 % (D ∈ [16, 64] px) | ✓ α = 4.09, écart max 9 %, 2 pts (+2 censurés) | ✓ α = 1.87, écart max 11 %, 4 pts (+0 censurés) | ✓ α = 3.34, écart max 9 %, 2 pts (+2 censurés) | ✓ α = 4.12, écart max 7 %, 2 pts (+2 censurés) |
| P3 demi-largeur IC ≤ 15 % | ✓ max 4 % | ✓ max 6 % | ✓ max 4 % | ✓ max 4 % |
| P4 parfait, jitter 0,05a, 5 % lacunes censurés | ✓ | ✓ | ✓ | ✓ |
| P5 RSA ≤ L_min | ✓ | ✓ | ✓ | ✓ |
| P6 détection ≥ 99 % | ✓ 100.00 % | ✓ 100.00 % | ✓ 100.00 % | ✓ 100.00 % |

### Calibration 64×64 (metric V0, n = 256 images par ensemble, seed 0, 52 s)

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

**Critères :**

| | TF | TR | FIB | PEN |
|---|---|---|---|---|
| P1 ξ croissant en D | ✓ | ✓ | ✓ | ✓ |
| P2 ξ = α·D à ±25 % (D ∈ [16, 64] px) | ✗ 0 pt mesuré | ✓ α = 1.71, écart max 5 %, 2 pts (+2 censurés) | ✗ 1 pt mesuré | ✗ 0 pt mesuré |
| P3 demi-largeur IC ≤ 15 % | ✓ max 4 % | ✓ max 6 % | ✓ max 9 % | ✓ max 3 % |
| P4 parfait, jitter 0,05a, 5 % lacunes censurés | ✓ | ✓ | ✓ | ✓ |
| P5 RSA ≤ L_min | ✓ | ✓ | ✓ | ✓ |
| P6 détection ≥ 99 % | ✓ 100.00 % | ✓ 100.00 % | ✓ 100.00 % | ✓ 100.00 % |

## G2 (28/11) : test de fumée, TF, R = 34 px, 128×128, 3000 pas

**Ce qui est testé :** toute la chaîne (données, CNN à champ dur, flow matching et DDPM, EMA, échantillonnage, contrôles de qualité, ξ) sur une L40S d'Engaging.

**Commandes** (depuis la racine du repo sur Engaging, code au commit 1c14a14) :
```
sbatch scripts/slurm/train.sbatch --family TF --size 128 --objective fm   --n_s 8 --steps 3000 --run-dir runs/smoke/TF_hrf34_fm_128
sbatch scripts/slurm/train.sbatch --family TF --size 128 --objective ddpm --n_s 8 --steps 3000 --run-dir runs/smoke/TF_hrf34_ddpm_128
sbatch scripts/slurm/sample.sbatch --run runs/smoke/TF_hrf34_fm_128
sbatch scripts/slurm/sample.sbatch --run runs/smoke/TF_hrf34_ddpm_128
```

| | Flow matching (Heun 50) | DDPM (ancestral 250) |
|---|---|---|
| Temps par pas (L40S, batch 64, bf16) | 0,141 s | 0,141 s |
| Temps pour 30k pas (estimé) | 1 h 10 | 1 h 10 |
| Échantillonnage de 256 images | 26 s | 67 s |
| Perte finale (train / val) | 0,079 / 0,080 | 0,013 / 0,010 |
| Points détectés / données | 1,011 | 1,000 |
| Taches propres (données : 100 %) | 97,8 % | 99,0 % |
| σ_loc | 0,040a | 0,040a |
| ξ | ≥ 128 | ≥ 128 |

**Premier échantillonnage DDPM, sans écrêtage de x̂0 : échec** (1,31 fois trop de taches, 49 % propres, ξ ≤ 24). L'échantillonneur divergeait dès t = T (pixels à ~27 000). Corrigé par l'écrêtage de x̂0 (DECISIONS) ; les chiffres du tableau sont ceux d'après la correction, sur les mêmes poids.

**Verdict G2 :** passé pour les deux méthodes (≥ 95 % des points, échantillons propres). ξ ≥ 128 pour TF dès R = 34 et 3000 pas : à rapprocher de la calibration (pour TF, ξ sature la boîte dès D = 6a).

## V1 (28/11) : second seuil ξ_0.8 pour TF et TR

**Ce qui change :** ξ est aussi mesuré au seuil r = 0,8 (ξ_0.8), pour TF et TR seulement. Monter le seuil ne rallonge pas la plage de mesure, il la décale vers les grands domaines (V0 : TF 2a à 4a, TR 3a à 8a ; 0,8 : TF 4a à 8a, TR 8a à 16a). Les deux seuils ensemble couvrent TF de 2a à 8a et TR de 3a à 16a. FIB et PEN gardent seulement ξ_1/2 (un jitter de 0,05a y fait déjà tomber r à ~0,8). P2 porte sur toutes les mosaïques mesurées avec D ≥ 16 px (V0 : D ≤ 64 px en plus). ξ_1/2 est inchangé (mêmes chiffres qu'en V0).

**Commandes :** `python scripts/calibrate_metric.py --size 64 --n 256 --seed 0` puis `--size 128`, code au commit d04f262 + modifications du commit V1 (hash dans results/calibration/*.json).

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


**Critères, ξ au seuil 0.8 :**

| | TF | TR |
|---|---|---|
| P1 ξ croissant en D | ✓ | ✓ |
| P2 ξ = α·D à ±25 % (D ≥ 16 px) | ✓ α = 1.80, écart max 22 %, 3 pts (+3 censurés) | ✗ α = 1.02, écart max 30 %, 3 pts (+3 censurés) |
| P3 demi-largeur IC ≤ 15 % | ✓ max 6 % | ✓ max 12 % |
| P4 parfait, jitter 0,05a, 5 % lacunes censurés | ✓ | ✓ |
| P5 RSA ≤ L_min | ✓ | ✓ |
| P6 détection ≥ 99 % | ✓ 100.00 % | ✓ 100.00 % |

**Lecture :**
- ξ_0.8 passe P1, P3 à P6 pour TF et TR. P2 échoue pour TR (écart de 30 %) : ξ_0.8 croît plus vite que D (34, 62, 113 px pour D = 8a, 12a, 16a). La relation est monotone mais pas proportionnelle, donc la conversion en taille de domaine équivalente se fera par interpolation sur la courbe de calibration, pas par un facteur α.
- ξ_0.8 est sensible au bruit de position pour TF et TR aussi (jitter 0,075a : ξ_0.8 au plancher). Le garde-fou de précision s'applique donc à ξ_0.8 pour toutes les familles (seuil : σ_loc des références à 0,05a).

**Test de fumée réévalué en V1** (`python scripts/sample.py --run runs/smoke/TF_hrf34_<m>_128 --step 3000 --eval-only`) : TF, R = 34 px, 3000 pas.

| | ξ_1/2 | ξ_0.8 | σ_loc |
|---|---|---|---|
| Flow matching | ≥ 128 | 103 [100, 106] | 0,040a |
| DDPM | ≥ 128 | 97 [93, 101] | 0,040a |

ξ_0.8 rend TF mesurable là où ξ_1/2 saturait.

## Wiener (28/11) : prédiction de l'hypothèse « données linéaires », 128×128

**Ce qui est fait :** pour chaque famille, spectre P(q) sur 2000 images d'entraînement, largeur du noyau de Wiener R_W(SNR) (même définition que R_eff des réseaux) et 256 échantillons de l'échantillonneur de Wiener (flow matching, Heun 50, seed 0), évalués avec le même code que les réseaux (`lro/evaluation.py`, mesure V1).

**Commande :** `python scripts/wiener.py --size 128` (code au commit 7e8d9b9 + ce commit), 5 min sur le Mac.

| Famille | R_W,90 (px), t_FM = 0,1 → 0,5 → 0,9 | R_W,50 (px) | Points / données | Taches propres | ξ_1/2 | ξ_0.8 |
|---|---|---|---|---|---|---|
| TF | 117 → 115 → 111 | 71 → 61 → 49 | 1.05 | 47 % | ≥ 128 | 112 |
| TR | 117 → 109 → 107 | 69 → 45 → 41 | 1.06 | 49 % | ≤ 24 | ≤ 24 |
| PEN | 121 → 117 → 117 | 81 → 71 → 65 | 0.93 | 54 % | ≤ 32 | - |
| FIB | 121 → 119 → 115 | 91 → 81 → 71 | 0.91 | 52 % | ≤ 24 | - |
| RSA | 95 → 89 → 63 | 9 → 7 → 3 | 0.97 | 48 % | n/a | - |

**Lecture :**
- Les prédictions du plan sont retrouvées : TF (noyau périodique) donne ξ ≥ boîte ; TR (covariance isotrope) donne ξ au plancher, alors que son noyau de Wiener est très étendu (R_W,90 ≈ 110 px) : un débruiteur linéaire non local ne crée pas l'ordre de TR, qui n'est que dans les statistiques d'ordre supérieur.
- R_W est presque indépendant du SNR pour les familles ordonnées (pics de Bragg : le noyau reste étendu même à faible bruit), mais diminue pour RSA (95 → 63 px).
- Réserve : les échantillons de Wiener sont des champs gaussiens, pas des images de taches (≈ 50 % de taches propres contre 100 % pour les données). Leur ξ est mesuré sur les maxima détectés d'un champ gaussien ; c'est la prédiction de l'hypothèse linéaire passée par notre chaîne de mesure, pas un motif de points.

## W1 et W1u (28/11) : CNN à champ dur et U-Net sur TR et TF, 128×128, 30k pas, mesure V1

**Réglages :** `configs/W1.tsv`, `configs/W1u.tsv` ; entraînement sur Engaging (L40S), échantillonnage (256 images, seed 0, Heun 50 pour FM, ancestral 250 avec écrêtage pour DDPM), évaluation et jacobiens sur le Mac (MPS).

**Commandes :** `bash scripts/slurm/submit_wave.sh configs/W1.tsv` (puis W1u) sur Engaging ; `bash scripts/analyze_local.sh configs/W1.tsv configs/W1u.tsv` ; `python scripts/summarize_wave.py configs/W1.tsv --out results/W1/summary.md` (idem W1u) ; `python scripts/memorization.py configs/W1.tsv configs/W1u.tsv` ; `python scripts/make_figures.py`. Code au commit 4bbc4b1 + ce commit. Deux runs (TR R = 34 FM, U-Net TR FM) ont planté à la reprise après préemption (bug corrigé, DECISIONS) puis repris depuis leur checkpoint.

**CNN à champ dur (W1) :**

| Famille | R (px) | Méthode | Pas | Perte val | Points / données | Taches propres | σ_loc (a) | ξ_1/2 (px) | ξ_0.8 (px) |
|---|---|---|---|---|---|---|---|---|---|
| TR | 18 | fm | 30000 | 0.119968 | 0.989 | 90.6 % | 0.057 | 35 [34, 35] | ≤ 24 † |
| TR | 18 | ddpm | 30000 | 0.016261 | 0.976 | 93.2 % | 0.052 | 36 [35, 36] | ≤ 24 † |
| TR | 34 | fm | 30000 | 0.084626 | 0.990 | 84.8 % | 0.029 | 66 [65, 68] | 25 [24, 25] |
| TR | 34 | ddpm | 30000 | 0.007205 | 0.985 | 95.2 % | 0.027 | 69 [67, 71] | 26 [25, 27] |
| TR | 66 | fm | 30000 | 0.058318 | 0.998 | 96.0 % | 0.011 | 121 [116, 127] | 52 [51, 53] |
| TR | 66 | ddpm | 30000 | 0.007300 | 0.991 | 97.4 % | 0.011 | 116 [110, 122] | 48 [46, 49] |
| TR | 130 | fm | 30000 | 0.041822 | 1.001 | 94.2 % | 0.004 | ≥ 128 | 105 [98, 114] |
| TR | 130 | ddpm | 30000 | 0.003395 | 1.000 | 96.1 % | 0.004 | ≥ 128 | 82 [78, 89] |
| TR | 10 | fm | 30000 | 0.179492 | 0.957 | 91.4 % | 0.098 | ≤ 24 | ≤ 24 † |
| TR | 10 | ddpm | 30000 | 0.030346 | 0.937 | 94.1 % | 0.085 | ≤ 24 | ≤ 24 † |
| TF | 10 | fm | 30000 | 0.156740 | 1.032 | 93.7 % | 0.100 | 48 [47, 49] | ≤ 24 † |
| TF | 10 | ddpm | 30000 | 0.024237 | 1.034 | 95.6 % | 0.086 | 74 [72, 76] | 30 [30, 31] † |
| TF | 18 | fm | 30000 | 0.096950 | 1.005 | 93.8 % | 0.053 | ≥ 128 | 65 [63, 65] † |
| TF | 18 | ddpm | 30000 | 0.010175 | 1.002 | 95.9 % | 0.043 | ≥ 128 | 86 [83, 89] |

**U-Net (W1u, 6,6 M de paramètres) :**

| Famille | R (px) | Méthode | Pas | Perte val | Points / données | Taches propres | σ_loc (a) | ξ_1/2 (px) | ξ_0.8 (px) |
|---|---|---|---|---|---|---|---|---|---|
| TR | None | fm | 30000 | 0.030355 | 1.000 | 100.0 % | 0.000 | ≥ 128 | ≥ 128 |
| TR | None | ddpm | 30000 | 0.001074 | 1.000 | 100.0 % | 0.000 | ≥ 128 | ≥ 128 |
| TF | None | fm | 30000 | 0.019363 | 0.999 | 100.0 % | 0.000 | ≥ 128 | ≥ 128 |
| TF | None | ddpm | 30000 | 0.000746 | 1.003 | 100.0 % | 0.000 | ≥ 128 | ≥ 128 |

**Champ réceptif effectif et rapport d'erreur à Wiener** (R_eff,90 en px et MSE réseau / MSE Wiener à t_FM = 0,1 / 0,5 / 0,9) :

| Run | R | R_eff,90 | MSE / MSE_Wiener |
|---|---|---|---|
| TR_hrf18_fm-v_128_s0 | 18 | 17 / 17 / 17 | 1.09 / 0.20 / 0.030 |
| TR_hrf34_fm-v_128_s0 | 34 | 33 / 31 / 29 | 1.05 / 0.07 / 0.014 |
| TR_hrf66_fm-v_128_s0 | 66 | 59 / 57 / 49 | 0.90 / 0.03 / 0.007 |
| TR_hrf130_fm-v_128_s0 | 130 | 109 / 103 / 75 | 0.50 / 0.01 / 0.005 |
| TR_unet_fm-v_128_s0 | global | 121 / 121 / 119 | 0.11 / 0.01 / 0.003 |
| TF_hrf18_fm-v_128_s0 | 18 | 19 / 19 / 17 | 1.89 / 0.41 / 0.063 |
| TF_unet_fm-v_128_s0 | global | 123 / 123 / 119 | 0.09 / 0.01 / 0.007 |

**Mémorisation** (distance RMS au plus proche voisin dans les 20k images d'entraînement, médiane sur 64 images) :

| Run | Échantillons | Images neuves (val) | Rapport |
|---|---|---|---|
| TR_hrf66_fm-v_128_s0 | 0.271 | 0.052 | 5.18 |
| TR_hrf66_ddpm-eps_128_s0 | 0.281 | 0.052 | 5.37 |
| TR_hrf130_fm-v_128_s0 | 0.211 | 0.052 | 4.03 |
| TR_hrf130_ddpm-eps_128_s0 | 0.229 | 0.052 | 4.37 |
| TR_unet_fm-v_128_s0 | 0.059 | 0.052 | 1.12 |
| TR_unet_ddpm-eps_128_s0 | 0.051 | 0.052 | 0.97 |
| TF_unet_fm-v_128_s0 | 0.006 | 0.004 | 1.36 |
| TF_unet_ddpm-eps_128_s0 | 0.004 | 0.004 | 1.01 |

**Lecture :**
- **TR, CNN à champ dur : ξ suit R.** ξ_1/2 ≈ 1,9 R (35, 66 à 69, 116 à 121 px pour R = 18, 34, 66), ξ_0.8 ≈ 0,8 R ; ajustement ξ = c·R^β : β = 0,97 (FM) et 0,91 (DDPM) au seuil 1/2, 1,08 et 0,86 au seuil 0,8. Avec la calibration (ξ_1/2 ≈ 1,87 D), les échantillons équivalent à des mosaïques de domaines de taille ≈ R. FM et DDPM concordent. R = 10 (< 2a) donne des échantillons imprécis (σ_loc ≈ 0,09a) et ξ au plancher. Wiener (statistiques d'ordre 2 seulement) est au plancher.
- **TF, CNN à champ dur : ξ ≫ R.** Dès R = 10, ξ_1/2 = 48 à 74 px, et R = 18 sature la boîte (ξ_0.8 = 65 à 86 px). L'ordre de TF est dans la covariance (Wiener donne ξ ≥ boîte) et un débruiteur local le propage bien au-delà de son champ.
- **U-Net : échantillons parfaits et champ effectif global.** 100 % de taches propres, σ_loc = 0, ξ ≥ 128 aux deux seuils, sur TR et TF, et R_eff,90 ≈ 120 px (toute l'image) à tous les SNR. Pas de mémorisation détectable : ses échantillons sont aussi loin du jeu d'entraînement que des images neuves (rapport 0,97 à 1,36 ; pour TF, famille à 2 paramètres, même les images neuves sont à 0,004 d'une image d'entraînement).
- **Rapport à Wiener :** à bruit fort, les CNN à petit R font moins bien que Wiener (MSE 1,1 à R = 18 sur TR) ; le U-Net fait 10 fois mieux (0,11), le CNN R = 130 à moitié (0,5).
- **Conséquence pour la question :** sur ces données, la localité n'est pas imposée par l'architecture U-Net (elle utilise toute l'image). Quand le champ est contraint (CNN), la portée de l'ordre est fixée par R pour TR, mais pas pour TF, dont l'ordre est dans les statistiques d'ordre 2. Le test qui reste : le même U-Net sur RSA (W2b), pour voir si son R_eff devient petit quand les données n'ont pas d'ordre à longue portée.

## W2a, W2t, W2s (28-29/11) : PEN, TF à R = 34 et 66, seeds 1 et 2 sur TR, 128×128, 30k pas, mesure V1

**Réglages :** `configs/W2a.tsv` (PEN, R = 18, 34, 66, 130 et U-Net, FM et DDPM), `configs/W2t.tsv` (TF, R = 34 et 66), `configs/W2s.tsv` (TR, R = 18, 34, 66, FM, seeds 1 et 2). Mêmes réglages que W1 pour l'entraînement, l'échantillonnage et l'évaluation.

**Commandes :** `bash scripts/slurm/submit_wave.sh configs/W2a.tsv` (puis W2t, W2s) sur Engaging ; `bash scripts/analyze_local.sh configs/W2a.tsv configs/W2t.tsv configs/W2s.tsv` ; `python scripts/summarize_wave.py configs/W2a.tsv --out results/W2a/summary.md` (idem W2t, W2s ; les tableaux de W1 et W1u ont été régénérés avec la nouvelle colonne Seed, mêmes chiffres) ; `python scripts/memorization.py configs/W2a.tsv configs/W2t.tsv configs/W2s.tsv` ; `python scripts/make_figures.py` (PEN ajouté, autres seeds en marqueurs creux, hors ajustement). Code au commit 1184a49 + ce commit. Aucun run n'a échoué.

**PEN (W2a) :**

| Famille | R (px) | Méthode | Seed | Pas | Perte val | Points / données | Taches propres | σ_loc (a) | ξ_1/2 (px) | ξ_0.8 (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| PEN | 18 | fm | 0 | 30000 | 0.157505 | 0.985 | 99.7 % | 0.041 | 87 [85, 89] | n/a |
| PEN | 18 | ddpm | 0 | 30000 | 0.022579 | 0.974 | 99.9 % | 0.034 | 101 [98, 104] | n/a |
| PEN | 34 | fm | 0 | 30000 | 0.104306 | 0.992 | 99.6 % | 0.022 | ≥ 128 | n/a |
| PEN | 34 | ddpm | 0 | 30000 | 0.013501 | 0.992 | 99.9 % | 0.020 | ≥ 128 | n/a |
| PEN | 66 | fm | 0 | 30000 | 0.070967 | 1.001 | 99.9 % | 0.010 | ≥ 128 | n/a |
| PEN | 66 | ddpm | 0 | 30000 | 0.007933 | 0.998 | 100.0 % | 0.009 | ≥ 128 | n/a |
| PEN | 130 | fm | 0 | 30000 | 0.051593 | 1.001 | 100.0 % | 0.003 | ≥ 128 | n/a |
| PEN | 130 | ddpm | 0 | 30000 | 0.005797 | 1.001 | 100.0 % | 0.007 | ≥ 128 | n/a |
| PEN | U-Net | fm | 0 | 30000 | 0.037232 | 1.000 | 100.0 % | 0.000 | ≥ 128 | n/a |
| PEN | U-Net | ddpm | 0 | 30000 | 0.001536 | 1.001 | 100.0 % | 0.000 | ≥ 128 | n/a |

**TF, R = 34 et 66 (W2t) :**

| Famille | R (px) | Méthode | Seed | Pas | Perte val | Points / données | Taches propres | σ_loc (a) | ξ_1/2 (px) | ξ_0.8 (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| TF | 34 | fm | 0 | 30000 | 0.058584 | 1.000 | 97.0 % | 0.027 | ≥ 128 | ≥ 128 |
| TF | 34 | ddpm | 0 | 30000 | 0.007123 | 0.998 | 97.9 % | 0.022 | ≥ 128 | ≥ 128 |
| TF | 66 | fm | 0 | 30000 | 0.036283 | 1.001 | 99.3 % | 0.010 | ≥ 128 | ≥ 128 |
| TF | 66 | ddpm | 0 | 30000 | 0.003227 | 1.002 | 99.6 % | 0.009 | ≥ 128 | ≥ 128 |

**TR, seeds 1 et 2 (W2s), à comparer à la seed 0 de W1 (ξ_1/2 = 35, 66, 121 ; ξ_0.8 ≤ 24, 25, 52) :**

| Famille | R (px) | Méthode | Seed | Pas | Perte val | Points / données | Taches propres | σ_loc (a) | ξ_1/2 (px) | ξ_0.8 (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| TR | 18 | fm | 1 | 30000 | 0.123425 | 0.976 | 92.0 % | 0.055 | 35 [34, 35] | ≤ 24 † |
| TR | 18 | fm | 2 | 30000 | 0.123758 | 0.993 | 91.7 % | 0.058 | 33 [32, 33] | ≤ 24 † |
| TR | 34 | fm | 1 | 30000 | 0.088926 | 0.977 | 89.2 % | 0.028 | 65 [63, 66] | 25 [25, 26] |
| TR | 34 | fm | 2 | 30000 | 0.084760 | 0.977 | 86.1 % | 0.028 | 68 [66, 69] | 26 [25, 27] |
| TR | 66 | fm | 1 | 30000 | 0.058807 | 0.984 | 86.6 % | 0.012 | ≥ 128 | 56 [55, 58] |
| TR | 66 | fm | 2 | 30000 | 0.058567 | 0.997 | 91.8 % | 0.012 | ≥ 128 | 55 [54, 57] |

**Champ réceptif effectif et rapport d'erreur à Wiener** (FM ; R_eff,90 en px et MSE réseau / MSE Wiener à t_FM = 0,1 / 0,5 / 0,9) :

| Run | R | R_eff,90 | MSE / MSE_Wiener |
|---|---|---|---|
| PEN_hrf18_fm-v_128_s0 | 18 | 17 / 17 / 15 | 1.23 / 0.28 / 0.039 |
| PEN_hrf34_fm-v_128_s0 | 34 | 33 / 31 / 25 | 1.18 / 0.06 / 0.022 |
| PEN_hrf66_fm-v_128_s0 | 66 | 61 / 53 / 35 | 0.99 / 0.02 / 0.014 |
| PEN_hrf130_fm-v_128_s0 | 130 | 103 / 87 / 43 | 0.66 / 0.01 / 0.010 |
| PEN_unet_fm-v_128_s0 | global | 121 / 123 / 119 | 0.25 / 0.00 / 0.004 |
| TF_hrf34_fm-v_128_s0 | 34 | 33 / 33 / 31 | 1.43 / 0.13 / 0.027 |
| TF_hrf66_fm-v_128_s0 | 66 | 63 / 61 / 51 | 0.64 / 0.04 / 0.014 |

**Mémorisation** (`results/memorization_W2a_W2t_W2s.json`) : rapport distance au plus proche voisin des échantillons / des images neuves de 1,56 (FM) et 1,80 (DDPM) pour le U-Net PEN, 3,2 à 4,4 pour les CNN PEN, 5,0 à 5,9 pour les seeds TR. Pas de mémorisation. (Pour les CNN TF, le rapport de 43 à 64 vient de ce que les images neuves de TF sont à 0,004 d'une image d'entraînement : famille à 2 paramètres, le rapport n'y a pas de sens.)

**Lecture :**
- **Seeds (TR) : le résultat principal est robuste.** ξ_1/2 = 35/35/33 (R = 18), 66/65/68 (R = 34) et 121/≥ 128/≥ 128 (R = 66) pour les seeds 0/1/2 ; ξ_0.8 = 25/25/26 (R = 34) et 52/56/55 (R = 66). L'écart entre seeds (≈ 5 %) est bien plus petit que l'effet de R.
- **TF : ξ ≫ R partout.** R = 34 et 66 saturent la boîte aux deux seuils, comme R = 18 au seuil 1/2 (W1).
- **PEN : ξ ≫ R aussi, alors que Wiener échoue.** R = 18 donne ξ_1/2 = 87 à 101 px (≈ 5 R), R ≥ 34 sature la boîte ; σ_loc sous le seuil du garde-fou (aucun †). Mais l'échantillonneur de Wiener est au plancher (ξ ≤ 32 px, 54 % de taches propres) : l'ordre de PEN n'est pas dans la covariance et un débruiteur local le propage quand même.
- **Conséquence :** la lecture de W1 (« l'ordre dépasse R quand il est dans les statistiques d'ordre 2 ») ne tient pas pour PEN. Ce qui sépare TR de TF et PEN, c'est l'orientation : elle est aléatoire dans TR (angle dans [0°, 60°)), fixe dans TF et PEN. Hypothèse : un débruiteur de champ R ne peut pas choisir une orientation commune au-delà de R (domaines de taille ≈ R), alors que la phase de translation (TF) et les phasons (PEN) se raccordent localement. Pour PEN, les règles d'assemblage locales des pavages de Penrose vont dans ce sens. Test direct possible : PEN à orientation aléatoire.
- **Champ effectif sur PEN :** le U-Net reste global (R_eff,90 ≈ 121 px à tous les SNR), comme sur TR et TF. Les CNN à grand R utilisent moins que leur champ à faible bruit (R = 130 : 103 px à t_FM = 0,1, 43 px à 0,9), plus nettement que sur TR.

## W2b (29/11) : U-Net sur RSA, contrôle positif MTF, Penrose à orientation aléatoire (PENR), 128×128, 30k pas, FM, mesure V1

**Commandes :** `AFTER=30962601 bash scripts/slurm/submit_wave.sh configs/W2b.tsv` (Engaging, array 30962603, ligne 6 resoumise en 30963601), `scripts/analyze_local.sh configs/W2b.tsv` (Mac), `python scripts/summarize_wave.py configs/W2b.tsv --out results/W2b/summary.md`, `python scripts/memorization.py configs/W2b.tsv`, `python scripts/make_figures.py`. Calibration PENR : `python scripts/calibrate_metric.py --size 128 --families PENR`.

| Famille | R (px) | Méthode | Seed | Pas | Perte val | Points / données | Taches propres | σ_loc (a) | ξ_1/2 (px) | ξ_0.8 (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| RSA | U-Net | fm | 0 | 30000 | 0.247487 | 1.001 | 100.0 % | - | n/a | n/a |
| MTF | 130 | fm | 0 | 30000 | 0.085721 | 1.000 | 100.0 % | 0.001 | ≥ 128 | 53 [52, 54] |
| MTF | U-Net | fm | 0 | 30000 | 0.080159 | 1.000 | 100.0 % | 0.000 | ≥ 128 | 53 [52, 55] |
| PENR | 18 | fm | 0 | 30000 | 0.177797 | 0.996 | 99.5 % | 0.046 | 34 [34, 35] | n/a |
| PENR | 34 | fm | 0 | 30000 | 0.138369 | 0.984 | 99.5 % | 0.032 | 45 [45, 46] | n/a |
| PENR | 66 | fm | 0 | 30000 | 0.096991 | 1.001 | 99.5 % | 0.017 | 80 [78, 83] | n/a |
| PENR | U-Net | fm | 0 | 30000 | 0.047032 | 1.001 | 100.0 % | 0.000 | ≥ 128 | n/a |

Référence données : MTF ξ_1/2 ≥ 128, ξ_0.8 = 53 [52, 55] px ; Wiener MTF ξ_1/2 = 74 px.

**U-Net contre Wiener, R_eff,50 du U-Net / R_W,50 de Wiener (px) et écart à Wiener, à t_FM = 0,1 / 0,3 / 0,5 / 0,7 / 0,9** (t_FM petit = bruit fort ; figure `unet_vs_wiener_128.png`) :

| Famille | R_eff,50 U-Net | R_W,50 | écart à Wiener |
|---|---|---|---|
| RSA | 11 / 9 / 9 / 19 / 55 | 9 / 7 / 7 / 5 / 3 | 0,00 / 0,04 / 0,42 / 0,76 / 0,87 |
| MTF | 35 / 45 / 43 / 49 / 53 | 33 / 23 / 19 / 17 / 15 | 0,06 / 0,64 / 0,94 / 0,99 / 0,99 |
| PENR | 83 / 81 / 79 / 75 / 61 | 67 / 63 / 61 / 57 / 51 | 0,52 / 0,99 / 1,00 / 0,99 / 0,99 |
| PEN | 87 / 89 / 89 / 87 / 75 | 81 / 73 / 71 / 69 / 65 | 0,76 / 0,99 / 1,00 / 1,00 / 0,99 |
| TR | 87 / 89 / 89 / 85 / 75 | 69 / 55 / 45 / 49 / 41 | 0,92 / 1,00 / 1,00 / 1,00 / 1,00 |
| TF | 91 / 91 / 89 / 85 / 81 | 71 / 65 / 61 / 53 / 49 | 0,89 / 0,97 / 0,99 / 1,00 / 1,00 |

RSA U-Net, R_eff,90 : 111 / 89 / 103 / 115 / 117 contre R_W,90 : 95 / 93 / 89 / 87 / 63 ; MSE / MSE_Wiener : 1,00 / 0,95 / 0,59 / 0,24 / 0,13.

**CNN PENR, R_eff,90 à t_FM = 0,1 / 0,5 / 0,9 :** R = 18 : 17 / 17 / 15 ; R = 34 : 27 / 29 / 23 ; R = 66 : 59 / 49 / 35.

**Mémorisation :** rapport échantillons / images neuves de 1,00 (RSA U-Net, MTF R = 130 et U-Net), 2,1 à 2,2 (CNN PENR), 1,33 (U-Net PENR). Pas de mémorisation.

**Lecture :**
- **Contrôle positif MTF réussi.** CNN R = 130 et U-Net donnent tous deux ξ_0.8 = 53 px, exactement la valeur des données. La mesure voit un ξ fini quand il existe, et aucun des deux modèles n'impose plus d'ordre que les données (le U-Net ne « répare » pas les parois de domaine).
- **PENR confirme l'hypothèse de l'orientation.** Même pavage que PEN, seule l'orientation devient aléatoire, et ξ_1/2 tombe de 87–101 px (PEN, R = 18) et ≥ 128 (R ≥ 34) à 34 / 45 / 80 px (ξ/R = 1,9 / 1,3 / 1,2). Même ordre de grandeur que TR (35 / 66 / 121). La galerie montre des domaines d'orientation de taille ≈ R. Le U-Net PENR reste parfait (≥ 128).
- **RSA : le U-Net devient local quand les données le sont, à bruit fort.** Même architecture que sur les familles ordonnées (R_eff,50 ≈ 85–90 px), mais sur RSA R_eff,50 = 9–11 px ≈ R_W,50 = 7–9 px pour t_FM ≤ 0,5, et le U-Net est alors presque égal à Wiener (écart ≤ 0,04 jusqu'à t_FM = 0,3). À bruit fort, la largeur du débruiteur suit celle de Wiener pour toutes les familles (de 11 px pour RSA à ≈ 90 px pour TF). À bruit faible, le U-Net s'écarte de Wiener (non linéaire) ; R_eff,50 = 45–55 px sur RSA vient d'une queue diffuse de petites valeurs du jacobien, à vérifier avant d'en tirer quoi que ce soit.

## Trajectoires de débruitage (29/11) : quand l'orientation se décide

**Commande :** `PYTHONPATH=src:scripts python scripts/figure_trajectory.py` (figures `trajectory_128.png` et `freezing_128.png`, données `results/freezing_128.npz`). Échantillonneur FM Heun 50 pas ; 16 échantillons par modèle (bruit de seed 100) pour la courbe ; figure à une seule seed (1). Ligne U-Net de la figure : même EDO résolue en 250 pas (échantillon final identique, accord 1,00 avec la version 50 pas).

**Mesure :** accord A(t) = moyenne sur les points de l'image finale de cos m(θ_t − θ_final), θ = orientation locale lissée sur 1,6a (m = 6 pour TR, 10 pour PEN et PENR), lue au point le plus proche de la prédiction x̂0(t) étirée en contraste, 0 si aucun point à moins de a. Ce n'est pas une fraction de carte figée.

| Modèle | t = 0,04 | 0,14 | 0,24 | 0,34 | 0,44 | 0,54 | 0,64 | 0,74 |
|---|---|---|---|---|---|---|---|---|
| TR, CNN R = 18 | 0,55 | 0,62 | 0,70 | 0,80 | 0,86 | 0,91 | 0,94 | 0,97 |
| TR, U-Net | 0,73 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |
| PEN, CNN R = 18 | 0,22 | 0,46 | 0,70 | 0,86 | 0,93 | 0,97 | 0,99 | 0,99 |
| PENR, CNN R = 18 | 0,13 | 0,20 | 0,29 | 0,45 | 0,61 | 0,76 | 0,86 | 0,92 |

Zoom U-Net (seed 1, 250 pas), accord à t = 0,036 / 0,040 / 0,044 / 0,048 / 0,052 / 0,056 / 0,060 : −0,09 / −0,18 / −0,05 / 0,29 / 0,56 / 0,96 / 1,00.

**Autres chiffres cités dans le rendu** (déjà dans les JSON de jacobien, reportés ici) : nombre de paramètres du CNN 1,49 / 1,55 / 1,68 / 1,95 / 2,47 M pour R = 10 / 18 / 34 / 66 / 130, U-Net 6,61 M ; U-Net RSA, écart à Wiener 0,001 (t = 0,1) et 0,045 (t = 0,3), R_eff,90 = 111 / 95 / 89 / 89 / 103 px pour t = 0,1 à 0,5 ; MSE / MSE_Wiener à t = 0,5 : PEN 0,004, PENR 0,008 ; pentes de calibration ξ_1/2 = α D : TR 1,87, TF 4,1, PEN 4,1, PENR 1,95.
