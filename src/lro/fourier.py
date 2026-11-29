"""Fourier tools on point sets, adapted from the author's earlier lattice-recovery research code
(Oct-Nov 2026). Copied functions: ``gauss_reduce``, ``dual_basis``, ``suppress``.
``refine_peak`` is generalized: the research version normalizes the exponential sum by the area
of a disk (points inside a ball of radius R); here the sum is weighted by a window w_j (e.g. a
Hann taper on a square tile) and normalized by sum(w_j).

Conventions: points r_j are in pixels (rows of an (n, 2) array, (x, y)); wavevectors k are in
cycles per pixel, so a plane wave is exp(2 i pi k . r). Bases are given as columns.
"""

from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi


def gauss_reduce(B: np.ndarray) -> np.ndarray:
    """Lagrange-Gauss reduced basis (columns): |b1| <= |b2| and |<b1, b2>| <= |b1|^2 / 2."""
    b1, b2 = B[:, 0].astype(float).copy(), B[:, 1].astype(float).copy()
    while True:
        if b1 @ b1 > b2 @ b2:
            b1, b2 = b2, b1
        mu = round((b1 @ b2) / (b1 @ b1))
        if mu == 0:
            break
        b2 = b2 - mu * b1
    return np.stack([b1, b2], axis=1)


def dual_basis(B: np.ndarray) -> np.ndarray:
    """Basis of the dual lattice: B^{-T}. For a lattice with basis B (columns, px), the Bragg
    peaks of the point set sit at the dual lattice vectors (cycles / px)."""
    return np.linalg.inv(B).T


def weighted_sum(points: np.ndarray, weights: np.ndarray, k: np.ndarray) -> np.ndarray:
    """M(k) = sum_j w_j exp(2 i pi k . r_j) / sum_j w_j, for one k (shape (2,)) or many (m, 2).

    |M(k)| is 1 when all weighted points are in phase for the plane wave k (perfect crystal,
    k a Bragg vector) and of order 1/sqrt(n) for disordered points.
    """
    k = np.atleast_2d(k)
    e = np.exp(1j * TWO_PI * (points @ k.T))            # (n, m)
    M = (weights[:, None] * e).sum(axis=0) / weights.sum()
    return M if M.size > 1 else M[0]


def refine_peak(points: np.ndarray, weights: np.ndarray, k0: np.ndarray, scale: float,
                max_shift: float = 1.0, iters: int = 8) -> tuple[np.ndarray, float]:
    """Maximize |M(k)|^2 by Newton's method starting from k0; return (k*, |M(k*)|).

    Same algorithm as the research version: we work in the variable u = scale (k - k0), where
    ``scale`` is the size of the window in px, so that the peak has a width of order 1 in u.
    Gradient and Hessian are analytic: with e_j = exp(2 i pi k . r_j) and c = 2 i pi / scale,
        M_i  = c   sum_j w_j r_ji e_j / W,
        M_il = c^2 sum_j w_j r_ji r_jl e_j / W,          W = sum_j w_j.
    If the Hessian of |M|^2 is not negative definite we take a bounded gradient step. If the
    optimum drifts more than ``max_shift`` (in u units) from k0 (jump to another peak), k0 is
    kept, as in the research code.
    """
    W = weights.sum()
    k0 = np.asarray(k0, float)
    c = 2j * np.pi / scale
    u = np.zeros(2)
    best_u, best_f = u.copy(), None
    for _ in range(iters):
        e = weights * np.exp(1j * TWO_PI * (points @ (k0 + u / scale)))
        M = e.sum() / W
        re = points * e[:, None]
        Mi = c * re.sum(axis=0) / W
        Mij = c * c * (re.T @ points) / W
        f = abs(M) ** 2
        g = 2.0 * np.real(np.conj(M) * Mi)
        H = 2.0 * np.real(np.outer(np.conj(Mi), Mi) + np.conj(M) * Mij)
        if best_f is None or f > best_f:
            best_u, best_f = u.copy(), f
        ev = np.linalg.eigvalsh(H)
        # Newton step only where the peak is strictly concave (with 1 or 2 points it can be flat
        # in one direction and H is singular): otherwise a small bounded gradient step
        if ev.max() < -1e-9 * max(1.0, abs(ev).max()):
            step = -np.linalg.solve(H, g)
        else:
            step = g / (np.linalg.norm(g) + 1e-300) * 0.1
        if np.linalg.norm(step) > 0.5:
            step *= 0.5 / np.linalg.norm(step)
        u = u + step
        if np.linalg.norm(step) < 1e-7:
            break
    # last iterate may be the best one
    f_last = abs(weighted_sum(points, weights, k0 + u / scale)) ** 2
    if f_last > best_f:
        best_u, best_f = u, f_last
    if np.linalg.norm(best_u) > max_shift:
        return k0, float(abs(weighted_sum(points, weights, k0)))
    return k0 + best_u / scale, float(np.sqrt(best_f))


def suppress(peaks: list, radius: float) -> list:
    """Non-maximum suppression on a list of (k, height): keep a peak only if no higher kept peak
    is within ``radius`` (removes the side lobes of a finite window)."""
    kept = []
    for p, h in sorted(peaks, key=lambda t: -t[1]):
        if all(np.linalg.norm(p - q) > radius for q, _ in kept):
            kept.append((p, h))
    return kept
