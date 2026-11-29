"""Point patterns with controlled long-range order.

Every generator works in units of the lattice spacing a (a = 1 here; ``render.py`` converts to
pixels). It returns an (n, 2) array of points covering the square [-margin, box + margin)^2,
where ``box`` is the image side in units of a. The margin makes sure that blobs whose centre is
just outside the image still show up at the border once rendered.

All families have the same number density as the triangular lattice, rho = 2 / sqrt(3) points per
a^2, so that no family is easier or harder to learn just because it has more or fewer points.

Every sample is a random draw: a random translation (and, for TR, a random rotation). A dataset
made of many draws is therefore statistically invariant under translations (stationary), which is
the setting of a translation-equivariant denoiser (6.7960 lec 4) and of the Wiener analysis (its
covariance is diagonal in Fourier space).

Families (see context/NOTATION.md)
----------------------------------
TF   triangular lattice, fixed orientation              periodic order
TR   triangular lattice, random orientation             periodic order, isotropic ensemble
FIB  product of two Fibonacci chains                    quasiperiodic, 4-fold
PEN  vertices of a Penrose rhombus tiling               quasiperiodic, 10-fold
RSA  random sequential adsorption, hard core 0.7a       no order, but realistic local exclusion
POI  Poisson points                                     no order at all
PENR PEN with a random orientation in [0, 36 deg)       W2b: is a random orientation what keeps
                                                        xi ~ R (TR) while PEN has xi >> R?
MTF  mosaic(TF, D = 32 px = 16/3 a) as training data    W2b positive control: a large-R model
                                                        must reproduce domains of size D
mosaic(F, D)  Voronoi cells of mean size D, each filled with an independent sample of F
              (finite domains of known size: calibrates the coherence length; it is also the
              "patch mosaic" null model of Kamb & Ganguli)
The matched Gaussian field (GRF) is an image-level control and lives in ``render.py``.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

TAU = (1.0 + 5.0 ** 0.5) / 2.0          # golden ratio
DENSITY = 2.0 / 3.0 ** 0.5              # points per a^2 (triangular lattice, a = 1)
HARD_CORE = 0.7                         # minimum distance for RSA and across mosaic walls (a)

# Fibonacci chain: tiles S (short) and L = TAU * S, with frequencies 1/TAU^2 and 1/TAU. Mean tile
# = S (1 + 1/TAU^2). The 2D product has density 1 / mean^2, matched to DENSITY.
FIB_MEAN = DENSITY ** -0.5
FIB_SHORT = FIB_MEAN * TAU ** 2 / (TAU ** 2 + 1.0)

# Penrose rhombus tiling with edge e: tiles are fat (area e^2 sin 72) and thin (e^2 sin 36) in
# ratio TAU : 1, and there is one vertex per tile on average, so the vertex density is
# 1 / (mean tile area). Edge chosen so that this density equals DENSITY.
_PEN_TILE_AREA = (TAU * np.sin(np.radians(72)) + np.sin(np.radians(36))) / (TAU + 1.0)
PEN_EDGE = (_PEN_TILE_AREA * DENSITY) ** -0.5

# New families go at the end: data.FAMILY_ID (hence the dataset seeds) of the others is unchanged.
FAMILIES_POINTS = ("TF", "TR", "FIB", "PEN", "RSA", "POI", "PENR", "MTF")
MTF_DOMAIN_A = 16.0 / 3.0                # domain size of MTF: 32 px at a = 6 px

# Smallest distance between two points of a perfect pattern (units of a). Wall clean-up in mosaics
# must stay below it, otherwise it would also delete legitimate points inside a domain.
MIN_DIST = {
    "TF": 1.0,
    "TR": 1.0,
    "FIB": FIB_SHORT,                                  # short tile, 0.673 a
    "PEN": 2.0 * np.sin(np.radians(18)) * PEN_EDGE,    # short diagonal of the thin rhombus, 0.638 a
    "RSA": HARD_CORE,
    "POI": 0.0,
}
MIN_DIST["PENR"] = MIN_DIST["PEN"]
MIN_DIST["MTF"] = HARD_CORE                     # pairs across a wall can be this close


def wall_min_dist(family: str) -> float:
    """Threshold used to remove colliding points across mosaic walls: HARD_CORE, but never more
    than 95 % of the pattern's own minimum distance."""
    return min(HARD_CORE, 0.95 * MIN_DIST[family])


def _rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _crop(points: np.ndarray, box: float, margin: float) -> np.ndarray:
    keep = np.all((points >= -margin) & (points < box + margin), axis=1)
    return points[keep]


# ---------------------------------------------------------------------------------------------
# Periodic: triangular lattice
# ---------------------------------------------------------------------------------------------

TRIANGULAR_BASIS = np.array([[1.0, 0.5], [0.0, 3.0 ** 0.5 / 2.0]])   # columns a1, a2 (a = 1)


def triangular(rng: np.random.Generator, box: float, margin: float = 1.0,
               random_orientation: bool = False) -> np.ndarray:
    """Triangular lattice, uniformly random translation; rotation uniform in [0, 60 deg) if asked.

    60 degrees is the full range of distinct orientations because the lattice has 6-fold symmetry.
    """
    theta = rng.uniform(0.0, np.pi / 3.0) if random_orientation else 0.0
    B = _rotation(theta) @ TRIANGULAR_BASIS
    # integer coordinates large enough to cover the window whatever the rotation
    half = (box / 2.0 + margin) * 2.0 ** 0.5 + 2.0
    n = int(np.ceil(half / (3.0 ** 0.5 / 2.0))) + 1
    i, j = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1), indexing="ij")
    ij = np.stack([i.ravel(), j.ravel()], axis=0)
    shift = B @ rng.random(2)                       # uniform in the unit cell
    pts = (B @ ij).T + shift + box / 2.0
    return _crop(pts, box, margin)


# ---------------------------------------------------------------------------------------------
# Quasiperiodic: Fibonacci product and Penrose tiling
# ---------------------------------------------------------------------------------------------


def fibonacci_chain(rng: np.random.Generator, length: float, short: float = FIB_SHORT) -> np.ndarray:
    """1D Fibonacci chain covering [0, length], random position in the hull.

    Cut-and-project formula: x_n = S n + (L - S) floor(n / TAU + phi). Consecutive differences are
    S or L = TAU S, arranged in the Fibonacci sequence; a uniform phase phi and a random starting
    index give a uniformly random patch of the infinite chain.
    """
    long = TAU * short
    phi = rng.random()
    n0 = int(rng.integers(10_000, 1_000_000))
    n = np.arange(n0, n0 + int(np.ceil(length / short)) + 4)
    x = short * n + (long - short) * np.floor(n / TAU + phi)
    x = x - x[0] - rng.uniform(0.0, long)
    return x[(x >= -long) & (x <= length + long)]


def fibonacci2d(rng: np.random.Generator, box: float, margin: float = 1.0) -> np.ndarray:
    """Cartesian product of two independent Fibonacci chains (quasiperiodic, 4-fold symmetric)."""
    xs = fibonacci_chain(rng, box + 2.0 * margin) - margin
    ys = fibonacci_chain(rng, box + 2.0 * margin) - margin
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return _crop(np.stack([X.ravel(), Y.ravel()], axis=1), box, margin)


def penrose(rng: np.random.Generator, box: float, margin: float = 1.0,
            edge: float = PEN_EDGE) -> np.ndarray:
    """Vertices of a Penrose rhombus tiling (de Bruijn's pentagrid method), edge length ``edge``.

    Five families of parallel lines {z : z . e_j + g_j = n}, e_j = (cos 2 pi j/5, sin 2 pi j/5).
    Each crossing point z of a line of family j and a line of family k is the centre of one
    rhombus; its four vertices are sum_i K_i e_i with K_i = ceil(z . e_i + g_i) for i != j, k and
    (K_j, K_k) in {n_j, n_j + 1} x {n_k, n_k + 1}. With sum(g_j) = 0 and generic g_j this is a
    genuine Penrose tiling; random g_j give a random patch of it. Vertices sit near (5/2) z, so we
    only need crossings with |z| <= (half-diagonal of the window) / 2.5.
    """
    e = np.array([[np.cos(2 * np.pi * j / 5), np.sin(2 * np.pi * j / 5)] for j in range(5)])
    g = rng.random(5)
    g = g - g.mean()                                  # sum(g) = 0: Penrose tiling
    half = (box / 2.0 + margin) * 2.0 ** 0.5 / edge + 2.0
    r_z = half / 2.5 + 2.0
    verts = []
    for j in range(5):
        for k in range(j + 1, 5):
            nj = np.arange(int(np.floor(-r_z + g[j])) - 1, int(np.ceil(r_z + g[j])) + 2)
            nk = np.arange(int(np.floor(-r_z + g[k])) - 1, int(np.ceil(r_z + g[k])) + 2)
            NJ, NK = np.meshgrid(nj, nk, indexing="ij")
            NJ, NK = NJ.ravel(), NK.ravel()
            A = np.stack([e[j], e[k]])                # rows e_j, e_k: A z = (n_j - g_j, n_k - g_k)
            z = np.linalg.solve(A, np.stack([NJ - g[j], NK - g[k]]))  # (2, m)
            inside = np.hypot(z[0], z[1]) <= r_z
            z, NJ, NK = z[:, inside], NJ[inside], NK[inside]
            K = np.ceil(e @ z + g[:, None]).astype(int)  # (5, m)
            for dj in (0, 1):
                for dk in (0, 1):
                    Kc = K.copy()
                    Kc[j], Kc[k] = NJ + dj, NK + dk
                    verts.append((e.T @ Kc).T)       # (m, 2)
    V = np.unique(np.round(np.concatenate(verts), 6), axis=0)
    shift = rng.random(2) * edge                     # extra random translation (harmless)
    V = edge * V + shift + box / 2.0
    return _crop(V, box, margin)


def penrose_rotated(rng: np.random.Generator, box: float, margin: float = 1.0) -> np.ndarray:
    """PEN rotated by an angle uniform in [0, 36 deg) about the centre of the image (the tiling
    has 10-fold symmetry, so this is a uniform random orientation, as TR is for TF).

    The tiling is first generated on a larger square, of half-side sqrt(2) (box / 2 + margin), so
    that after any rotation it still covers the whole window [-margin, box + margin)^2."""
    theta = rng.uniform(0.0, np.pi / 5.0)
    half = (box / 2.0 + margin) * 2.0 ** 0.5 + 1.0
    pts = penrose(rng, box, margin=half - box / 2.0)
    c = box / 2.0
    return _crop((pts - c) @ _rotation(theta).T + c, box, margin)


# ---------------------------------------------------------------------------------------------
# Disordered controls
# ---------------------------------------------------------------------------------------------


def poisson(rng: np.random.Generator, box: float, margin: float = 1.0) -> np.ndarray:
    """Poisson points at density DENSITY: no correlation at all (blobs may overlap)."""
    side = box + 2.0 * margin
    n = rng.poisson(DENSITY * side ** 2)
    return rng.uniform(-margin, box + margin, size=(n, 2))


def rsa(rng: np.random.Generator, box: float, margin: float = 1.0, hard_core: float = HARD_CORE,
        max_failures: int = 20_000) -> np.ndarray:
    """Random sequential adsorption: propose uniform points, keep those at least ``hard_core``
    away from every kept point, until DENSITY is reached.

    Same density and the same short-range exclusion as an ordered pattern, but no order beyond a
    few spacings: it is the main 'disorder' reference of the coherence metric. A cell list of
    side ``hard_core`` makes each test O(1).
    """
    side = box + 2.0 * margin
    target = int(round(DENSITY * side ** 2))
    cell = hard_core
    grid: dict[tuple[int, int], list[int]] = {}
    pts = np.empty((target, 2))
    n, failures = 0, 0
    r2 = hard_core ** 2
    while n < target:
        if failures > max_failures:
            raise RuntimeError(f"RSA jammed at {n}/{target} points")
        p = rng.uniform(0.0, side, size=2)
        ci, cj = int(p[0] // cell), int(p[1] // cell)
        ok = True
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for q in grid.get((ci + di, cj + dj), ()):
                    d = pts[q] - p
                    if d @ d < r2:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            pts[n] = p
            grid.setdefault((ci, cj), []).append(n)
            n += 1
            failures = 0
        else:
            failures += 1
    return pts - margin


# ---------------------------------------------------------------------------------------------
# Mosaics: finite domains of known size
# ---------------------------------------------------------------------------------------------

_GENERATORS = {
    "TF": lambda rng, box, margin: triangular(rng, box, margin, random_orientation=False),
    "TR": lambda rng, box, margin: triangular(rng, box, margin, random_orientation=True),
    "FIB": fibonacci2d,
    "PEN": penrose,
    "RSA": rsa,
    "POI": poisson,
    "PENR": penrose_rotated,
    "MTF": lambda rng, box, margin: mosaic("TF", rng, box, MTF_DOMAIN_A, margin),
}


def sample(family: str, rng: np.random.Generator, box: float, margin: float = 1.0) -> np.ndarray:
    """One random pattern of the given family (points in units of a)."""
    try:
        gen = _GENERATORS[family]
    except KeyError:
        raise ValueError(f"no point generator for family {family!r}") from None
    return gen(rng, box, margin)


def remove_close_pairs(pts: np.ndarray, min_dist: float = HARD_CORE) -> np.ndarray:
    """Greedily drop points so that no two kept points are closer than ``min_dist``."""
    pairs = cKDTree(pts).query_pairs(min_dist, output_type="ndarray")
    keep = np.ones(len(pts), dtype=bool)
    for i, j in pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]:
        if keep[i] and keep[j]:
            keep[j] = False
    return pts[keep]


def mosaic(family: str, rng: np.random.Generator, box: float, domain: float,
           margin: float = 1.0) -> np.ndarray:
    """Voronoi mosaic with mean cell area domain^2, each cell an independent sample of ``family``.

    Seeds are Poisson points of density 1 / domain^2, so cells have mean linear size ~domain.
    Inside a cell the pattern is perfect; across a wall it jumps to an independent translation
    (and orientation for TR, patch for PEN/FIB). Points that collide across a wall (closer than
    ``wall_min_dist(family)``) are removed so that blobs do not merge; points inside a domain are
    never removed because the threshold is below the pattern's own minimum distance.
    """
    side = box + 2.0 * margin
    n_seeds = max(1, rng.poisson(side ** 2 / domain ** 2))
    seeds = rng.uniform(-margin, box + margin, size=(n_seeds, 2))
    tree = cKDTree(seeds)
    parts = []
    for s in range(n_seeds):
        pts = sample(family, rng, box, margin)
        _, owner = tree.query(pts)
        parts.append(pts[owner == s])
    return remove_close_pairs(np.concatenate(parts), wall_min_dist(family))
