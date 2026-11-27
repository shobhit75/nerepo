from pathlib import Path
import csv
import numpy as np
from radial_vortex_solver import solve_vortex, energy, flux, bps_diagnostics, fields
from bps_independent_solver import solve_bps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
PROFILES = DATA / 'profiles'
PROFILES.mkdir(parents=True, exist_ok=True)

BETAS = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 4.00]
NS = [1, 2, 3]
rows = []
solutions = {}

for beta in BETAS:
    for n in NS:
        v = solve_vortex(n, beta)
        solutions[(beta, n)] = v
        E = energy(v)
        Phi = flux(v)
        row = {
            'beta': beta, 'n': n, 'energy': E, 'energy_over_2pi': E/(2*np.pi),
            'flux': Phi, 'energy_minus_2pi_n': E - 2*np.pi*n,
            'solver_nodes': v.sol.x.size,
        }
        if beta == 1.0:
            d = bps_diagnostics(v)
            row.update({
                'bps_scalar_residual_inf': d['scalar_residual_inf'],
                'bps_gauge_residual_inf': d['gauge_residual_inf'],
                'bps_square_gap': d['square_gap'],
                'bps_identity_mismatch': d['identity_mismatch'],
            })
        rows.append(row)

for beta in BETAS:
    e1 = next(x['energy'] for x in rows if x['beta'] == beta and x['n'] == 1)
    e2 = next(x['energy'] for x in rows if x['beta'] == beta and x['n'] == 2)
    e3 = next(x['energy'] for x in rows if x['beta'] == beta and x['n'] == 3)
    rows.append({'beta': beta, 'n': '3-1-2', 'energy': e3-e1-e2, 'energy_over_2pi': (e3-e1-e2)/(2*np.pi)})

cols = ['beta','n','energy','energy_over_2pi','flux','energy_minus_2pi_n','solver_nodes',
        'bps_scalar_residual_inf','bps_gauge_residual_inf','bps_square_gap','bps_identity_mismatch']
with (DATA/'energies.csv').open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)

# Profiles at all scan points, including B(r)=n a'/r.
for (beta, n), v in solutions.items():
    r = np.linspace(1e-4, 30.0, 5000)
    f, fp, a, ap, B = fields(v, r)
    with (PROFILES/f'beta_{beta:g}_n{n}.csv').open('w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['r','f','fp','a','ap','B']); w.writerows(zip(r,f,fp,a,ap,B))

# Domain and initial-mesh convergence for beta=1,n=3.
conv = []
for R in [12, 15, 20, 25, 30, 40]:
    v = solve_vortex(3, 1.0, R=R, N=250, tol=2e-9)
    conv.append({'test':'domain','parameter':R,'energy':energy(v),'flux':flux(v),'nodes':v.sol.x.size})
for N in [80, 120, 180, 260, 360]:
    v = solve_vortex(3, 1.0, R=30.0, N=N, tol=2e-9)
    conv.append({'test':'initial_mesh','parameter':N,'energy':energy(v),'flux':flux(v),'nodes':v.sol.x.size})
with (DATA/'convergence.csv').open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(conv[0].keys())); w.writeheader(); w.writerows(conv)

# Independent first-order BPS solver cross-check.
ind = []
for n in NS:
    c, sol = solve_bps(n, R=20.0, r0=1e-4)
    r = np.linspace(1e-3, 15.0, 50000)
    fs, a_s = sol.sol(r)
    v = solutions[(1.0, n)]
    fb, _, ab, _, _ = fields(v, r)
    ind.append({
        'n': n, 'shooting_c': c,
        'max_abs_delta_f': float(np.max(np.abs(fs-fb))),
        'max_abs_delta_a': float(np.max(np.abs(a_s-ab))),
        'shooting_f_R20': float(sol.y[0,-1]),
        'shooting_a_R20': float(sol.y[1,-1]),
    })
with (DATA/'bps_independent.csv').open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(ind[0].keys())); w.writeheader(); w.writerows(ind)

print('completed radial scan and validation package')
