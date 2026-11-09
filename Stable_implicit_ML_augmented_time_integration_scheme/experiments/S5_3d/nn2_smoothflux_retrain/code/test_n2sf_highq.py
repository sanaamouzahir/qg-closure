"""test_n2sf_highq.py -- laptop, files only (no sims): n2sf_highq_report.py on the two real run_ltj2 rows (old stop rule; folder names
adapted to g10s_plain / g10s_net__w<sha8>) and on a synthetic row with pieces at depths 0..3; the histogram, the rates, the order
formula on a known 2-rung example, the search table and the md / csv files.
    python -B test_n2sf_highq.py [<dir with the run_ltj2 rows>]"""
import glob
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n2sf_highq_report as HQ  # noqa: E402
import n2sf_names as NM  # noqa: E402

OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


TMP = tempfile.mkdtemp(prefix="n2sf_hq_")
real_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, *([".."] * 6), "ltj2_records"))
real = sorted(glob.glob(os.path.join(real_dir, "*TGVL_64_N0065.json")))

# ---- the order formula on a known 2-rung example: e = C dt^3 -> p = 3 both ways
ls, pr = HQ.orders([(0.02, 5.0 * 0.02 ** 3), (0.01, 5.0 * 0.01 ** 3)])
check("order: e = C dt^3 on 2 rungs -> least squares 3 and adjacent pair 3 (%s, %s)" % (ls, pr),
      abs(ls - 3.0) < 1e-12 and len(pr) == 1 and abs(pr[0][2] - 3.0) < 1e-12)
ls, pr = HQ.orders([(0.04, 2e-6), (0.02, 1e-6), (0.01, 1e-6 / 4)])
check("order: pairs in increasing dt: (0.01, 0.02) p = 2, (0.02, 0.04) p = 1; least squares between",
      abs(pr[0][2] - 2) < 1e-12 and abs(pr[1][2] - 1) < 1e-12 and 1 < ls < 2)
check("order: fewer than 2 finite points -> None", HQ.orders([(0.01, 1e-6), (0.02, None)])[0] is None)

# ---- synthetic row: dt = 1, pieces at depths 0..3 (sizes 2, 4, 8, 16), one rejected piece, one accepted full step
syn = dict(case="KHr_64", N=20, arm_id=NM.ARM_PLAIN, completed=True, dt=1.0, err_T_rel_l2=1e-8, err_T_scheme_norm=2e-8, steps_detail=[
    dict(kind="three_step", fell_back=False, dt=1.0, attempts=[dict(passes=[dict(k=0, q_D=1.0), dict(k=1, rate_tested=0.4), dict(k=2, q_D=0.2)])],
         pieces=[]),
    dict(kind="three_step_substep_fallback", fell_back=True, dt=1.0, attempts=[dict(passes=[dict(k=0), dict(k=1, rate_tested=1.6)])],
         pieces=[dict(h=0.5, depth=0, ok=True, rates=[0.3, 0.5]), dict(h=0.5, depth=0, ok=False, rates=[1.2]),
                 dict(h=0.25, depth=1, ok=True, rates=[0.1]), dict(h=0.125, depth=2, ok=True, rates=[0.2, 0.2]),
                 dict(h=0.0625, depth=3, ok=True, rates=[0.4])])])
check("steps: 1 accepted full-dt step, 1 fallback, 0 failed, 2 steps", HQ.steps_of(syn) == (1, 1, 0, 2))
h = HQ.piece_hist(syn)
check("pieces: accepted only, one per size dt/2 .. dt/16 at depths 0..3: %s" % h, h == {(2, 0): 1, (4, 1): 1, (8, 2): 1, (16, 3): 1})
rt = HQ.rates_of(syn)
check("rates: attempt first = median(0.4, 1.6) = 1.0, all k >= 1 median(0.4, 0.2, 1.6) = 0.4; piece first median(0.3, 1.2, 0.1, 0.2, "
      "0.4) = 0.3, all median = 0.3: %s" % rt, rt["att_first"] == 1.0 and abs(rt["att_med"] - 0.4) < 1e-12 and rt["piece_first"] == 0.3
      and abs(rt["piece_med"] - 0.3) < 1e-12 and rt["n_piece"] == 5)

# ---- a tree: real rows (if found) + the synthetic one + searches
out = os.path.join(TMP, "run_n2sf")
J = os.path.join(out, "json", HQ.CAMP)
runs = os.path.join(J, "runs")
plain = os.path.join(out, "gen", "out", "json", HQ.CAMP, "runs", NM.ARM_PLAIN)       # plain from gen/out (no eval copy)
os.makedirs(plain)
sha_out = "abcdef01" + "0" * 56
os.makedirs(os.path.join(TMP, "models", "n2sf_out_picard"))
json.dump(dict(weights_sha256=sha_out), open(os.path.join(TMP, "models", "n2sf_out_picard", "manifest.json"), "w"))
net_aid = NM.ARM_NET + "__w" + sha_out[:8]
os.makedirs(os.path.join(runs, net_aid))
for p in real:
    r = json.load(open(p))
    if "net" in os.path.basename(p):
        r["arm_id"] = net_aid
        json.dump(r, open(os.path.join(runs, net_aid, "TGVL_64_N0065.json"), "w"))
    else:
        r["arm_id"] = NM.ARM_PLAIN
        json.dump(r, open(os.path.join(plain, "TGVL_64_N0065.json"), "w"))
json.dump(syn, open(os.path.join(plain, "KHr_64_N0020.json"), "w"))
syn2 = dict(syn, N=40, dt=0.5, err_T_rel_l2=1e-8 / 8, err_T_scheme_norm=2e-8 / 8)
json.dump(syn2, open(os.path.join(plain, "KHr_64_N0040.json"), "w"))
for sc, norm, ns in (("rk4", "rel_l2", 33), ("rk4", "scheme", None)):
    d = os.path.join(J, "cmpmatch", "%s__%s" % (sc, norm), NM.ARM_PLAIN)
    os.makedirs(d, exist_ok=True)
    json.dump(dict(N_star=ns, N_arm=20, err_N_star=9e-9 if ns else None, verdict="exact" if ns else "does not reach"),
              open(os.path.join(d, "KHr_64_N0020.json"), "w"))
os.makedirs(os.path.join(J, "match", NM.ARM_PLAIN))
json.dump(dict(N_star=60, N_arm=20, verdict="exact"), open(os.path.join(J, "match", NM.ARM_PLAIN, "KHr_64_N0020.json"), "w"))
T = HQ.write(out, None, None, os.path.join(TMP, "models"))
arms = sorted(set((d["case"], d["arm"]) for d in T["1_steps"]))
check("rows: plain from gen/out, the net labelled OUT via the manifest sha: %s" % arms,
      ("KHr_64", "plain") in arms and (not real or (("TGVL_64", "plain") in arms and ("TGVL_64", "net OUT") in arms)))
o = [d for d in T["4b_orders"] if d["case"] == "KHr_64" and d["arm"] == "plain"]
check("orders on the 2 synthetic rungs: 3 in both norms (%s)" % [(d["norm"], d["least_squares"]) for d in o],
      len(o) == 2 and all(abs(d["least_squares"] - 3.0) < 1e-9 for d in o))
e = [d for d in T["5_equal_error"] if d["case"] == "KHr_64" and d["N"] == 20]
check("searches: RK4 both norms (N* 33 ratio 1.65; 'not found'), ARK3 from match/ (60): %s" % [(d["comparator"], d["norm"], d["N_star"]) for d in e],
      {(d["comparator"], d["norm"]): d["N_star"] for d in e} == {("rk4", "rel_l2"): 33, ("rk4", "scheme"): "not found", ("ark3", "rel_l2"): 60}
      and any(d["steps_ratio"] == 1.65 for d in e))
if real:
    st = {d["arm"]: d for d in T["1_steps"] if d["case"] == "TGVL_64"}
    pc = {d["arm"]: d for d in T["2_pieces"] if d["case"] == "TGVL_64"}
    rr = {d["arm"]: d for d in T["3_rates"] if d["case"] == "TGVL_64"}
    check("real rows (TGVL_64 N 65, old rule): 0 accepted full steps of 62, every step a fallback: %s" % [(a, d["accepted_full"], d["fallback"], d["steps"]) for a, d in st.items()],
          all(d["accepted_full"] == 0 and d["fallback"] == d["steps"] == 62 for d in st.values()))
    check("real rows: accepted pieces counted by size (plain: 124 at dt/2, depth 0): %s" % [(a, d["dt/2"], d["dt/4"], d["by depth"]) for a, d in pc.items()],
          pc["plain"]["dt/2"] == 124 and pc["plain"]["by depth"] == "d0:124" and pc["net OUT"]["dt/2"] > 0)
    check("real rows: first-pass rates finite for attempts and pieces: %s" % [(a, d["att_first"], d["piece_first"]) for a, d in rr.items()],
          all(HQ.fin(d["att_first"]) and HQ.fin(d["piece_first"]) for d in rr.values()))
else:
    print("SKIP the real-row checks: no run_ltj2 rows in %s" % real_dir)
md = open(os.path.join(out, "md_highq", "HIGHQ_REPORT.md")).read()
check("md + 6 csv written; header has the in-sample caveat and Part 2's plain", "In-sample caveat" in md and "stop-fix run" in md
      and len(glob.glob(os.path.join(out, "md_highq", "*.csv"))) == 6)
check("overrides: --runs-dir / --plain-dir / --out accepted by main()", HQ.main(["--out", out, "--runs-dir", runs, "--plain-dir", plain]) == 0)

shutil.rmtree(TMP, ignore_errors=True)
n_bad = sum(1 for _n, v in OK if not v)
print("ALL OK (%d checks)" % len(OK) if not n_bad else "%d FAILED of %d" % (n_bad, len(OK)))
sys.exit(1 if n_bad else 0)
