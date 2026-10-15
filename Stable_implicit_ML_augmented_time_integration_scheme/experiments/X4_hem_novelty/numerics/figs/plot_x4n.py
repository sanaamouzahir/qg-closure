import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
NUM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = lambda f: json.load(open(os.path.join(NUM, "out", f)))
F = lambda f: os.path.join(NUM, "figs", f)

d = O("x4_d_real_rows.json"); d = [r for r in d if r["zL"] != 0]
z = np.abs([r["zL"] for r in d])
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(z, [r["rho"] for r in d], label="largest root modulus over the imaginary z_N axis")
ax.loglog(z, [r["absPE"] for r in d], label="|P/E(z_L)|")
ax.set_xlabel("|z_L|"); ax.set_ylabel("value"); ax.legend(); fig.tight_layout(); fig.savefig(F("fig1_rho_real_zL.png"), dpi=150); plt.close(fig)

t = [r for r in O("x4_c_estimator.json")["c_table"] if r["x"] != 0]
x = -np.array([r["x"] for r in t])
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
a.semilogx(x, [r["ratio"] for r in t]); a.set_xlabel("-x"); a.set_ylabel("ratio")
b.loglog(x, np.abs([r["W_om_exact"] for r in t]), label="|W_om_exact|")
b.loglog(x, np.abs([r["W_om_rat"] for r in t]), label="|W_om_rat|")
b.loglog(x, 4/x**3, "--", label="4/|x|^3")
b.set_xlabel("-x"); b.set_ylabel("magnitude"); b.legend(); fig.tight_layout(); fig.savefig(F("fig2_estimator_ratio.png"), dpi=150); plt.close(fig)

e = O("x4_e_gamma.json"); s = e["sweep"]; g = [r["g"] for r in s]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].semilogy(g, [r["sup_err"] for r in s], label="sup_err")
ax[0].axhline(e["pfloor_sup"], color="k", ls="--", label="locked denominator"); ax[0].set_ylabel("sup_err"); ax[0].legend()
ax[1].plot(g, [r["max_|PE(iy)|_y>0"] for r in s]); ax[1].set_ylabel("max_|PE(iy)|_y>0")
v = np.abs([r["min_PE_neg_axis"] for r in s]); v[v == 0] = np.nan
ax[2].semilogy(g, v); ax[2].set_ylabel("size of the negative lobe of P/E on the negative axis")
for q in ax: q.set_xlabel("g")
fig.tight_layout(); fig.savefig(F("fig3_gamma_sweep.png"), dpi=150); plt.close(fig)

c = O("x4_ijk.json")["i_complex"]
fig, ax = plt.subplots(figsize=(6, 4))
for ang in sorted({r["angle"] for r in c}):
    rr = sorted([r for r in c if r["angle"] == ang], key=lambda r: r["r"])
    ax.semilogx([r["r"] for r in rr], [r["max_rho_closed"] for r in rr], label=f"angle {ang}")
ax.axhline(1, color="k", lw=0.8); ax.set_xlabel("r"); ax.set_ylabel("max_rho_closed"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(F("fig4_sum_stability.png"), dpi=150); plt.close(fig)
