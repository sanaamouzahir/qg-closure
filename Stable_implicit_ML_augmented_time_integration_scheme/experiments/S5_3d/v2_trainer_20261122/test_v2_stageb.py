"""test_v2_stageb.py -- v2_stageb's pure parts on the REAL bn_select / bn_classes with the REAL bn_config_v2.json and a
synthetic census (test input only): (a) class_v2: pass-budget rejects -> L (counted reject pass >= 6) / E (2-5) / W (a
rate > 1.5 before the reject pass); other rows keep class_alt17; (b) derived config: E eligible, E quota 150, the
file's own classes untouched; (c) select: E steps drawn, no TEST step, the passes are gate-open picks with >= 2 floors,
FIT runs' last 20 % of steps go to SELECT; (d) tasks: one per (case, rung), max-steps = last selected step + 1."""
import json
import os
import random
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v2_stageb as B  # noqa: E402
NF = [0]
CFGP = os.path.join(os.path.dirname(HERE), "nn2_inloop1", "benign_v1", "bn_config_v2.json")


def check(name, cond):
    print("%s %s" % ("PASS" if cond else "FAIL", name), flush=True)
    if not cond:
        NF[0] += 1


def row(case, split, rung, n, cls_alt, reason, rates, passes):
    dof = [100.0 / (1 + i) for i in range(passes)]
    ks = [k for k, r in enumerate(rates) if k >= 2 and r is not None and 0.4 < r <= 2.5]
    return dict(case=case, flow="TGV", kappa0="0.1", split=split, rung=str(rung), dt="0.01", n=str(n),
                t_mid=str(1.2 + 0.01 * (n + 0.5)), third=str(1 + min(2, 3 * n // rung)), **{"class": cls_alt},
                class_alt17=cls_alt, passes=str(passes), reject_pass="", reason=reason, late_rate="", max_rate_from2="",
                w_kind="", gate_open_passes_G1_G5=str(len(ks)), gate_open_ks=json.dumps(ks), rates=json.dumps(rates),
                d_over_floor=json.dumps(dof), ch19_25_gate_open="[]")


def main():
    cfg = json.load(open(CFGP))
    r_late = row("TGVk0p1_64", "FIT", 130, 10, "W", "pass_budget", [None] + [0.95] * 7, 8)
    r_early = row("TGVk0p1_64", "FIT", 130, 11, "W", "pass_budget", [None, 0.5, 0.97, 0.98], 4)
    r_wild = row("TGVk0p1_64", "FIT", 130, 12, "W", "pass_budget", [None, 0.5, 1.7, 0.9, 0.9, 0.9, 0.9, 0.9], 8)
    r_s = row("TGVk0p1_64", "FIT", 130, 13, "S", "theta", [None] + [0.8] * 11, 12)
    check("(a) class_v2: late L, early E, wild W, others alt17", [B.class_v2(r, cfg) for r in (r_late, r_early, r_wild, r_s)]
          == ["L", "E", "W", "S"])
    dc = B.derived_config(cfg)
    check("(b) derived: E eligible + quota 150, source config untouched",
          "E" in dc["classes"]["eligible"] and dc["quotas"]["fit_per_case_per_round"]["E"] == 150
          and "E" not in cfg["classes_alt17"]["eligible"] and "E" not in cfg["quotas"]["fit_per_case_per_round"])
    rng = random.Random(0)
    rows = []
    for case, split in (("TGVk0p1_64", "FIT"), ("TGVk0p2_64", "SELECT"), ("TGVk0p4_64", "TEST")):
        for n in range(200):
            kind = rng.choice(("S", "M", "late", "early"))
            if kind == "S":
                rows.append(row(case, split, 200, n, "S", "theta", [None] + [0.8] * 11, 12))
            elif kind == "M":
                rows.append(row(case, split, 200, n, "M", "theta", [None] + [0.6] * 7, 8))
            elif kind == "late":
                rows.append(row(case, split, 200, n, "W", "pass_budget", [None] + [0.95] * 7, 8))
            else:
                rows.append(row(case, split, 200, n, "W", "pass_budget", [None, 0.5, 0.97, 0.98], 4))
    rows_census = rows
    d = tempfile.mkdtemp()
    cen = os.path.join(d, "steps.csv")
    B.write_csv(cen, rows, B.BS.read_csv.__defaults__ and list(rows[0]) or list(rows[0]))
    sel, ps, flags = B.select(cfg, cen, os.path.join(d, "sel"))
    cls = {s["class"] for s in sel}
    check("(c) E and L steps drawn (%s), no TEST step, FIT tail to SELECT" % sorted(cls),
          {"E", "L"} <= cls and not any(s["case"] == "TGVk0p4_64" for s in sel)
          and any(s["case"] == "TGVk0p1_64" and s["split"] == "SELECT" for s in sel))
    okp = all(int(p["k"]) >= 2 and float(p["d_over_floor"]) >= 2.0 for p in ps)
    check("(c) %d net-off passes, all gate-open k >= 2 with >= 2 floors" % len(ps), ps and okp)
    T = B.tasks(os.path.join(d, "sel"))
    mx = {}
    for p in ps:
        key = (p["case"], int(p["rung"]))
        mx[key] = max(mx.get(key, 0), int(p["n"]) + 1)
    check("(d) tasks %s" % [(t[0], t[1], t[2]) for t in T], all(mx[(t[0], t[1])] == t[2] for t in T) and len(T) == len(mx))
    # (f) main D24: C8 off-cells do not halt; listed with target / achieved / deficit; their records tagged c8_off = 1
    dd = tempfile.mkdtemp()
    sel = os.path.join(dd, "sel")
    os.makedirs(sel)
    json.dump(B.derived_config(cfg), open(os.path.join(sel, "cfg_v2_stageb.json"), "w"))
    base = dict(split="FIT", source="net-off", round=0, d_over_floor=10.0, level="full", c7_rel=0.001,
                ustar_residual_over_nu=5e-13)
    rows = [dict(base, rid="a%d" % i, case="TGVk0p1_64", twin_class="S", n=10 + i, sha256="s%d" % i) for i in range(200)]
    rows += [dict(base, rid="b%d" % i, case="TGVk0p1_64", twin_class="L", n=300 + i, sha256="t%d" % i) for i in range(60)]
    B.write_csv(os.path.join(dd, "index_parts", "x.csv"), rows, B.INDEX_COLS)
    chk = B.index(cfg, sel, dd)
    idx = B.read_csv(os.path.join(dd, "record_index.csv"))
    tagged = {r["twin_class"] for r in idx if r["c8_off"] == "1"}
    offc = [(c["cls"], c["quota"], c["records"], c["deficit"]) for c in chk["C8_cells_off"]]
    check("(f) D24: halts on nothing (ok %s), L cell off listed %s, only its records tagged %s" % (chk["ok"], offc, tagged),
          chk["ok"] and offc == [("L", 150, 60, 90)] and tagged == {"L"} and chk["C8_records_tagged"] == 60)
    # (g) main D25 (b): unlabelled steps per (case, class) from gen_stat; > 5 % flagged
    os.makedirs(os.path.join(dd, "gen_stat"), exist_ok=True)
    json.dump(dict(case="TGVk0p1_64", steps_by_class=dict(S=dict(wanted=100, failed=2), L=dict(wanted=50, failed=5))),
              open(os.path.join(dd, "gen_stat", "TGVk0p1_64_N0130.json"), "w"))
    chk = B.index(cfg, sel, dd)
    flagged = [(c["cls"], c["failed"], c["wanted"]) for c in chk["unlabelled_cells_over_5pct"]]
    check("(g) D25: cells over 5 %% unlabelled flagged %s (S 2 %% not)" % flagged, flagged == [("L", 5, 50)])
    # (h) main D25 (c): smoke selection = one step of every class present (here F absent: None), k = 2
    cen2 = os.path.join(dd, "cen.csv")
    B.write_csv(cen2, rows_census, list(rows_census[0]))
    picks = B.smoke_selection(cfg, cen2, os.path.join(dd, "sel_smoke"))
    sp = B.read_csv(os.path.join(dd, "sel_smoke", "selected_passes_netoff.csv"))
    check("(h) D25 smoke picks %s, passes k %s" % (picks, sorted({p["k"] for p in sp})),
          picks["F"] is None and all(picks[c] is not None for c in ("M", "S", "L", "E")) and {p["k"] for p in sp} == {"2"})
    # (i) main 23 Nov: fd_map_residual per class; > 1e-11 tagged fd_off; a class with > 5 % tagged is flagged
    rows_i = [dict(base, rid="c%d" % i, case="TGVk0p1_64", twin_class="M", n=600 + i, sha256="u%d" % i,
                   fd_map_residual=(3e-11 if i < 10 else 2e-12), fd_map_residual_source=B.FD_SRC_NEW) for i in range(100)]
    rows_i += [dict(base, rid="d%d" % i, case="TGVk0p1_64", twin_class="S", n=800 + i, sha256="v%d" % i,
                    fd_map_residual=(3e-11 if i < 2 else 2e-12), fd_map_residual_source=B.FD_SRC_NEW) for i in range(100)]
    di = tempfile.mkdtemp()
    B.write_csv(os.path.join(di, "index_parts", "x.csv"), rows_i, B.INDEX_COLS)
    chk = B.index(cfg, sel, di)
    fm = chk["fd_map"]
    tags = sum(1 for r in B.read_csv(os.path.join(di, "record_index.csv")) if r["fd_off"] == "1")
    check("(i) fd_map: M 10 %% tagged flagged, S 2 %% not; %d records tagged; %s" % (tags, fm["classes_over_5pct"]),
          fm["classes_over_5pct"] == ["M"] and tags == 12 and fm["fd_map_residual_by_class"]["S"]["tagged"] == 2)
    # (j) main 23 Nov (L010): pre-23dadc16 rows (no fd column) take ustar_residual_over_nu with the OLD source named
    rows_j = [dict(base, rid="e%d" % i, case="TGVk0p8_64", twin_class="M", n=900 + i, sha256="w%d" % i) for i in range(5)]
    dj = tempfile.mkdtemp()
    B.write_csv(os.path.join(dj, "index_parts", "x.csv"), rows_j, [c for c in B.INDEX_COLS if not c.startswith("fd_")])
    chk = B.index(cfg, sel, dj)
    idx = B.read_csv(os.path.join(dj, "record_index.csv"))
    check("(j) old rows: fd value from ustar_residual_over_nu, source named %s" % chk["fd_map"]["sources"],
          chk["fd_map"]["sources"] == {B.FD_SRC_OLD: 5} and all(r["fd_map_residual"] == "5e-13" for r in idx))
    # (k) job 30153455: every generation attempt gets a fresh twin folder (a retry never meets earlier records)
    import time as _t
    r1 = B.twin_root("/x/twin")
    _t.sleep(0.01)
    r2 = B.twin_root("/x/twin")
    check("(k) fresh twin folder per attempt: %s != %s" % (r1, r2), r1 != r2 and os.path.dirname(r1) == "/x/twin")
    lk = [B.label_ok(dict(method=m, res_over_nu=r)) for m, r in
          (("picard", 9e-13), ("picard", 2.1e-12), ("newton", 2.1e-12), ("newton", 2e-11), ("newton", None))]
    check("(e) label rule (n2d3): Picard <= 1e-12, Newton <= 1e-11: %s" % lk, lk == [True, False, True, False, False])
    print("%d failed" % NF[0])
    return NF[0]


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
