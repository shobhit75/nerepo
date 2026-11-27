from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figures'; DATA=ROOT/'data'; PROF=DATA/'profiles'
FIG.mkdir(exist_ok=True)

df=pd.read_csv(DATA/'energies.csv')
v=df[df['n'].astype(str).isin(['1','2','3'])].copy()
v['E_over_2pi']=v.energy/(2*np.pi)
b=df[df['n'].astype(str)=='3-1-2'].copy(); b['Delta_over_2pi']=b.energy/(2*np.pi)

fig,ax=plt.subplots(figsize=(6.3,4.2))
for n in [1,2,3]:
 s=v[v['n'].astype(str)==str(n)].sort_values('beta'); ax.plot(s.beta,s.E_over_2pi,marker='o',label=fr'$n={n}$')
ax.set_xlabel(r'$\beta$'); ax.set_ylabel(r'$E_n/(2\pi)$'); ax.set_title('Radial vortex energies'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'energy_vs_beta.pdf'); plt.close(fig)

fig,ax=plt.subplots(figsize=(6.3,4.2))
s=b.sort_values('beta'); ax.axhline(0,lw=1); ax.axvline(1,lw=1,ls='--'); ax.plot(s.beta,s.Delta_over_2pi,marker='o'); ax.set_xlabel(r'$\beta$'); ax.set_ylabel(r'$\Delta E_3/(2\pi)$'); ax.set_title(r'$E_3-E_1-E_2$'); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(FIG/'binding_vs_beta.pdf'); plt.close(fig)

fig,ax=plt.subplots(figsize=(6.3,4.2))
for n in [1,2,3]:
 d=pd.read_csv(PROF/f'beta_1_n{n}.csv'); ax.plot(d.r,d.f,label=fr'$f$, $n={n}$'); ax.plot(d.r,d.a,ls='--',label=fr'$a$, $n={n}$')
ax.set_xlim(0,10); ax.set_ylim(-.02,1.03); ax.set_xlabel(r'$r$'); ax.set_ylabel(r'$f(r),\ a(r)$'); ax.set_title('Critical-coupling radial profiles'); ax.grid(alpha=.25); ax.legend(ncol=2,fontsize=8); fig.tight_layout(); fig.savefig(FIG/'critical_profiles.pdf'); plt.close(fig)

fig,ax=plt.subplots(figsize=(6.3,4.2))
for n in [1,2,3]:
 d=pd.read_csv(PROF/f'beta_1_n{n}.csv'); ax.plot(d.r,d.B,label=fr'$n={n}$')
ax.set_xlim(0,10); ax.set_xlabel(r'$r$'); ax.set_ylabel(r'$B(r)$'); ax.set_title('Magnetic-field profiles at beta=1'); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'critical_magnetic_field.pdf'); plt.close(fig)
