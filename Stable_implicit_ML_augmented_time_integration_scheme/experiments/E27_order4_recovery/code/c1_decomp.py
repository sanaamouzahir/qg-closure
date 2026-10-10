"""C1 cost decomposition from already-fetched gate entries (no cluster, no jax).
Reads results/GATE{,_T}/entries/NEW__{H1,Q1a,HOT}*.json and splits raw f and wall into
start interval (RK3 over the first interval + history f) vs steps; per step: passes, inner its,
f by purpose (res_base = f(u) of each true residual G, res_slope = f(u + e f(u)) of each G (the FD slope /
N-dot quotient), prod1 = one FD chord product per inner iteration), and wall by phase."""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def load(tag):
    out = []
    for fn in sorted(glob.glob(os.path.join(RES, tag, "entries", "NEW__*.json"))):
        b = os.path.basename(fn)
        if not any(c in b for c in ("H1_128", "Q1a_128", "HOT_64")):
            continue
        d = json.load(open(fn))
        r = d.get("row", {})
        if "steps" not in r:
            continue
        out.append((tag, b, r))
    return out


def summarize(tag, b, r):
    st = r["steps"]
    tot = r["totals"]
    cat = {}
    ph = {}
    nG = 0
    cg_heat = cg_tot = pred_cg = 0
    A_s = Minv_s = 0.0
    for s in st:
        for k, v in (s.get("f_by_purpose") or {}).items():
            cat[k] = cat.get(k, 0) + v
        for k, v in (s.get("phases_s") or {}).items():
            ph[k] = ph.get(k, 0.0) + v
        nG += s.get("n_true_G") or 0
        cg_heat += s.get("cg_its_heat") or 0
        cg_tot += s.get("cg_its_total") or 0
        pred_cg += s.get("n_pred_cg_its") or 0
        A_s += s.get("A_s") or 0.0
        Minv_s += s.get("Minv_s") or 0.0
    n = len(st)
    ok = [s for s in st if not s.get("failed")]
    return dict(tag=tag, entry=b, case=r["case"], M=r["M"], status=r["status"], steps=n,
                f_total=tot["f_raw_total"], f_start=tot["f_raw_start"], f_steps=tot["f_raw_steps"],
                wall_total=tot["wall_total_s"], wall_start=tot["wall_start_s"], wall_steps=tot["wall_steps_s"],
                passes=tot["passes"], inner=tot["inner_its"], nG=nG, cat=cat, ph=ph,
                cg_heat=cg_heat, cg_tot=cg_tot, pred_cg=pred_cg, A_s=A_s, Minv_s=Minv_s,
                t_f_ms=r.get("t_f_ms"), nLx=tot.get("n_L_exact"), nLf=tot.get("n_L_frozen"),
                unit=r.get("unit", {}), mheat=r.get("mheat_counts", {}))


def main():
    rows = [summarize(*e) for tag in ("GATE", "GATE_T") for e in load(tag)]
    rows.sort(key=lambda x: (x["tag"], x["case"], x["M"]))
    print("| set | case | M | status | steps | f total | f start (%) | f steps | f/step | passes/step | inner/pass | true G/step | res_base | res_slope | prod1 | check f_steps = sum cat | wall total | wall start (%) | wall/step s | solve phase % of step wall | heat CG its/step | A s | M^-1 s | f s (n_f*t_f) |")
    print("|" + "---|" * 24)
    for x in rows:
        c = x["cat"]
        sc = sum(c.values())
        n = max(x["steps"], 1)
        tf = (x["t_f_ms"] or 0) / 1e3
        sol = x["ph"].get("i_solve", 0.0)
        print(f"| {x['tag']} | {x['case']} | {x['M']} | {x['status']} | {x['steps']} | {x['f_total']} | {x['f_start']} ({100*x['f_start']/x['f_total']:.0f}%) | {x['f_steps']} | {x['f_steps']/n:.1f} | {x['passes']/n:.2f} | {x['inner']/max(x['passes'],1):.2f} | {x['nG']/n:.2f} | {c.get('res_base',0)} | {c.get('res_slope',0)} | {c.get('prod1',0)} | {sc == x['f_steps']} | {x['wall_total']:.1f} | {x['wall_start']:.1f} ({100*x['wall_start']/x['wall_total']:.0f}%) | {x['wall_steps']/n:.2f} | {100*sol/max(x['wall_steps'],1e-9):.0f} | {x['cg_heat']/n:.0f} | {x['A_s']:.1f} | {x['Minv_s']:.1f} | {x['f_steps']*tf:.1f} |")
    json.dump(rows, open(os.path.join(RES, "C1_decomp.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
