"""Regularized radial Abelian-Higgs vortex solver.

The singular radial equations are regularized with
    f(r) = r**n F(r),   a(r) = r**2 A(r)
so that collocation can include r=0 without imposing a finite-radius
Dirichlet condition on f and a themselves.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.integrate import solve_bvp


@dataclass
class VortexSolution:
    n: int
    beta: float
    R: float
    sol: object


def solve_vortex(
    n: int,
    beta: float,
    R: float = 30.0,
    N: int = 300,
    tol: float = 2e-9,
    max_nodes: int = 50000,
) -> VortexSolution:
    if n < 1 or int(n) != n:
        raise ValueError("n must be a positive integer")
    if beta <= 0:
        raise ValueError("beta must be positive")

    n = int(n)
    r = np.linspace(0.0, R, N)

    # Smooth initial guess with correct asymptotics for F=f/r^n and A=a/r^2.
    q = np.ones_like(r)
    q[1:] = np.tanh(r[1:]) / r[1:]
    F0 = q**n
    G0 = np.gradient(F0, r)
    G0[0] = 0.0
    A0 = 1.0 / (r * r + 4.0 * n)
    H0 = np.gradient(A0, r)
    H0[0] = 0.0
    y0 = np.vstack((F0, G0, A0, H0))

    def fun(x, y):
        F, G, A, H = y
        out = np.empty_like(y)
        out[0] = G
        out[2] = H
        m = x > 0.0
        z = x[m]
        out[1, m] = (
            -(2 * n + 1) * G[m] / z
            - n * n * (2 * A[m] - z * z * A[m] * A[m]) * F[m]
            - 0.5 * beta * (1.0 - z ** (2 * n) * F[m] * F[m]) * F[m]
        )
        out[3, m] = (
            -3.0 * H[m] / z
            - z ** (2 * n - 2) * F[m] * F[m] * (1.0 - z * z * A[m])
        )

        # Regular limits at r=0.
        out[1, ~m] = -(
            2.0 * n * n * A[~m] + 0.5 * beta
        ) * F[~m] / (2.0 * n + 2.0)
        out[3, ~m] = -0.25 * F[~m] * F[~m] if n == 1 else 0.0
        return out

    def bc(ya, yb):
        # Regularity at r=0, vacuum at r=R.
        return np.array([ya[1], ya[3], yb[0] - R ** (-n), yb[2] - R ** (-2)])

    sol = solve_bvp(fun, bc, r, y0, tol=tol, max_nodes=max_nodes)
    if not sol.success:
        raise RuntimeError(f"BVP failed for n={n}, beta={beta}: {sol.message}")
    return VortexSolution(n=n, beta=beta, R=R, sol=sol)


def fields(vortex: VortexSolution, r: np.ndarray):
    n = vortex.n
    r = np.asarray(r, dtype=float)
    if np.any(r <= 0):
        raise ValueError("fields() expects r>0")
    F, G, A, H = vortex.sol.sol(r)
    f = r**n * F
    fp = n * r ** (n - 1) * F + r**n * G
    a = r * r * A
    ap = 2.0 * r * A + r * r * H
    B = n * ap / r
    return f, fp, a, ap, B


def energy(vortex: VortexSolution, num: int = 120000) -> float:
    n, beta, R = vortex.n, vortex.beta, vortex.R
    r = np.linspace(1e-6, R, num)
    f, fp, a, ap, _ = fields(vortex, r)
    density = (
        fp**2
        + n * n * (1.0 - a) ** 2 * f**2 / r**2
        + n * n * ap**2 / r**2
        + 0.25 * beta * (1.0 - f**2) ** 2
    )
    return float(2.0 * np.pi * np.trapezoid(r * density, r))


def flux(vortex: VortexSolution) -> float:
    n, R = vortex.n, vortex.R
    _, _, a, _, _ = fields(vortex, np.array([1e-6, R]))
    return float(2.0 * np.pi * n * (a[-1] - a[0]))


def bps_diagnostics(vortex: VortexSolution, num: int = 120000):
    if not np.isclose(vortex.beta, 1.0):
        raise ValueError("BPS diagnostics require beta=1")
    n, R = vortex.n, vortex.R
    r = np.linspace(0.0, R, num)
    F, G, A, H = vortex.sol.sol(r)
    # Evaluate the first-order residuals in regularized variables so that
    # the coordinate singularity at r=0 is not introduced numerically.
    Rs = r**n * G + n * r**(n + 1) * A * F
    Rg = n * (2.0 * A + r * H) - 0.5 * (1.0 - r**(2 * n) * F * F)
    square_gap = 2.0 * np.pi * np.trapezoid(r * (Rs * Rs + Rg * Rg), r)
    E = energy(vortex, num=num)
    target = 2.0 * np.pi * n
    return {
        "scalar_residual_inf": float(np.max(np.abs(Rs))),
        "gauge_residual_inf": float(np.max(np.abs(Rg))),
        "square_gap": float(square_gap),
        "energy": float(E),
        "energy_gap": float(E - target),
        "identity_mismatch": float(E - target - square_gap),
        "target": float(target),
    }
