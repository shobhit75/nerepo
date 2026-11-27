"""Independent first-order Bogomolny solver for beta=1.

This is deliberately separate from the second-order collocation solver.
It provides an independent critical-coupling/profile check rather than
replacing the general-beta radial calculation.
"""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import root_scalar


def solve_bps(n: int, R: float = 20.0, r0: float = 1e-4):
    n = int(n)

    def integrate(c, dense_output=False):
        # Bogomolny-series start: f=c r^n(1-r^2/8+...),
        # a=r^2/(4n)+O(r^{2n+2}).
        f0 = c * r0**n * (1.0 - r0**2 / 8.0)
        a0 = r0**2 / (4.0 * n)

        def rhs(r, y):
            f, a = y
            return [n * (1.0 - a) * f / r, r * (1.0 - f * f) / (2.0 * n)]

        return solve_ivp(
            rhs,
            (r0, R),
            [f0, a0],
            rtol=3e-12,
            atol=1e-16,
            max_step=0.01,
            dense_output=dense_output,
        )

    brackets = {1: (0.55, 0.65), 2: (0.21, 0.26), 3: (0.065, 0.08)}

    def endpoint(c):
        sol = integrate(c)
        return sol.y[0, -1] - 1.0

    root = root_scalar(endpoint, bracket=brackets[n], xtol=1e-13, rtol=1e-13)
    return root.root, integrate(root.root, dense_output=True)


def profile(n: int, R: float = 15.0):
    c, sol = solve_bps(n, R=R)
    r = np.linspace(1e-3, R, 100000)
    f, a = sol.sol(r)
    fp = n * (1.0 - a) * f / r
    ap = r * (1.0 - f * f) / (2.0 * n)
    B = n * ap / r
    return c, r, f, a, fp, ap, B


def bps_energy(n: int, R: float = 20.0) -> float:
    c, sol = solve_bps(n, R=R)

    def density(r):
        f, a = sol.sol(r)
        fp = n * (1.0 - a) * f / r
        ap = r * (1.0 - f * f) / (2.0 * n)
        return r * (fp**2 + n*n*(1-a)**2*f**2/r**2 + n*n*ap**2/r**2 + 0.25*(1-f*f)**2)

    return float(2.0 * np.pi * quad(density, 1e-4, R, epsabs=1e-12, epsrel=1e-12, limit=500)[0])
