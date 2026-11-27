"""Lightweight reproducibility checks for the published Paper X data."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "energies.csv")
v = df[df["n"].astype(str).isin(["1", "2", "3"])].copy()

# General scan: check that all requested cases are present.
assert set(np.round(v["beta"].unique(), 2)) == {0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 4.00}
assert set(v["n"].astype(int).unique()) == {1, 2, 3}

# Critical point: energy and flux benchmarks.
b1 = v[np.isclose(v["beta"], 1.0)]
for _, row in b1.iterrows():
    n = int(row["n"])
    assert abs(row["energy"] - 2*np.pi*n) < 1e-6
    assert abs(row["flux"] - 2*np.pi*n) < 1e-8
    assert row["bps_scalar_residual_inf"] < 2e-8
    assert row["bps_gauge_residual_inf"] < 2e-8

# Static crossover signs away from beta=1.
delta = df[df["n"].astype(str) == "3-1-2"].set_index("beta")["energy_over_2pi"]
assert all(delta.loc[b] < 0 for b in [0.25, 0.50, 0.75])
assert all(delta.loc[b] > 0 for b in [1.25, 1.50, 2.00, 4.00])

print("Paper X result checks passed.")
