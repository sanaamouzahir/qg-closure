"""Slide figure: measured shock radius R(t) (JAX-Fluids, 128^3, no heat conduction)
vs Sedov-Taylor R = xi0 (E t^2 / rho0)^(1/5). Writes PNG, PDF and deviations.csv."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, FuncFormatter

HERE = Path(__file__).resolve().parent
CSV = HERE.parent / "sedov_k0_fetch" / "ORCD" / "N128_t1.2" / "tables" / "diagnostics.csv"

XI0, RHO0 = 1.15167, 1.0          # gamma = 5/3
E = 1.9736e-3                      # deposited energy, README_N128.md (E_total - 9.0e-4)

def r_sedov(t):
    return XI0 * (E * t**2 / RHO0) ** 0.2

data = np.genfromtxt(CSV, delimiter=",", names=True, dtype=None, encoding="utf-8")
t = np.asarray(data["t"], float)
r = np.asarray(data["shock_r_mean"], float)
keep = (t > 0) & np.isfinite(r)
t, r = t[keep], r[keep]

dev = r / r_sedov(t) - 1.0
with open(HERE / "deviations.csv", "w") as f:
    f.write("t,R_measured,R_sedov,rel_dev\n")
    for a, b, c, d in zip(t, r, r_sedov(t), dev):
        f.write(f"{a:.10g},{b:.10g},{c:.10g},{d:.6f}\n")

fit = (t >= 0.25) & (t <= 1.2 + 1e-3)
slope, icpt = np.polyfit(np.log(t[fit]), np.log(r[fit]), 1)
print(f"fitted log-slope over [0.25, 1.2] ({fit.sum()} pts): {slope:.4f}  (theory 0.4)")
for tq in (0.05, 0.5, 1.0, 1.2008):
    i = np.argmin(abs(t - tq))
    print(f"t={t[i]:.4f}  dev={100*dev[i]:+.1f}%")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15,
                     "axes.linewidth": 1.0, "xtick.major.width": 1.0, "ytick.major.width": 1.0})
fig, ax = plt.subplots(figsize=(7, 4.5))
tt = np.geomspace(0.04, 1.3, 400)
ax.loglog(tt, r_sedov(tt), "-", color="#1f3b73", lw=2.2, label=r"Sedov–Taylor, $\xi_0$ = 1.152", zorder=2)
ax.loglog(t, r, "o", ms=6, mfc="#d1495b", mec="white", mew=0.7, label=r"JAX-Fluids 128$^3$", zorder=3)
ax.set_xlim(0.04, 1.3)
xt = [0.05, 0.1, 0.2, 0.5, 1.0]
yt = [0.1, 0.15, 0.2, 0.3, 0.4]
fmt = FuncFormatter(lambda v, _: f"{v:g}")
ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_major_formatter(fmt)
ax.yaxis.set_major_locator(FixedLocator(yt)); ax.yaxis.set_major_formatter(fmt)
ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("t"); ax.set_ylabel("shock radius R")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=13, loc="upper left")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"sedov_Rt_loglog.{ext}", dpi=300)
