"""bn_select.py -- spec v1 Stage B (§7, which steps) and Stage C (§8, which passes).  Pure python, no jax.
Inputs are the census tables (bn_census.py tables: census/steps.csv) and, for in-loop rounds, the passes.csv of a HERMES
run (bn_run --bn-mode net); every threshold, quota and the seed come from the config.

Stage B, per FIT / SELECT run (case, rung):
  1. drop the first `drop_first_steps` steps (after the start ramp: step index n counts full steps after the ramp);
  2. keep eligible classes (config classes.eligible, M S L) -- the class column chosen by --class-col
     (class = the literal §2 reading, class_alt17 = the reading that reproduces §17; ruling pending);
  3. group by (class, time-third);
  4. draw without replacement, seeded (config stage_b.seed + a stable hash of (case, class)), round-robin over the three
     thirds (equal shares), until the quota of the (case, class) cell is covered at the records-per-step rate of §8
     (net-off: netoff_max_per_step) -- steps are pooled over the case's rungs;
  5. a (case, class) cell needs >= min_distinct_steps_per_cell distinct steps: fewer -> the cell is flagged
     'add rungs' (never more records per step);
  6. the list (case, rung, n, class, third, seed, split) is written BEFORE any array (selected_steps.csv).
  Split (§4): FIT runs -> steps in the last select_tail_frac of the window are SELECT (contiguous, by time), the rest FIT;
  SELECT case -> SELECT; TEST never drawn.
Stage C, per selected step:
  net-off: candidates = gate-open passes (census gate_open_ks: G1..G5 with q_Phi = plain rate), minus ||d_k|| < 2 floors;
           take the first, and one seeded random among the others (<= netoff_max_per_step).
  in-loop: candidates = passes with net_on in a HERMES run whose twin class is eligible, minus ||d_k|| < 2 floors and
           q_Phi > G4; take first, last (before the stop / reject), one seeded random in between (<= inloop_max_per_step).
           Attempts the net fails to converge: kept up to inloop_nonconverged_max_frac of the round (oldest drop last).
    python -B bn_select.py steps  --config CFG --census RUN/census/steps.csv --out OUTDIR [--class-col class]
    python -B bn_select.py netoff --config CFG --steps OUTDIR/selected_steps.csv --census RUN/census/steps.csv --out OUTDIR"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys

SEL_COLS = ("case", "flow", "kappa0", "rung", "n", "class", "third", "t_mid", "split", "seed", "draw_order", "quota",
            "select_case")
PASS_COLS = ("case", "rung", "n", "class", "split", "k", "source", "round", "pick", "d_over_floor", "q_phi", "seed")


def sub_seed(seed, *key):
    h = hashlib.sha256(("%s|" % seed + "|".join(str(k) for k in key)).encode()).hexdigest()
    return int(h[:15], 16)


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(p, rows, cols):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def split_of_step(row, cfg, tail_cut):
    """§4: SELECT case -> SELECT; FIT case -> SELECT when the step's mid time lies in the last tail of the window"""
    if row["split"] == "SELECT":
        return "SELECT"
    if row["split"] != "FIT":
        return "TEST"
    return "SELECT" if float(row["t_mid"]) >= tail_cut[(row["case"], int(row["rung"]))] else "FIT"


def tail_cuts(rows, frac):
    """per run: t0 + (1 - frac) (T - t0), from the run's own step times (t_mid of first / last step +- dt/2)"""
    out, by = {}, {}
    for r in rows:
        by.setdefault((r["case"], int(r["rung"])), []).append(r)
    for key, rs in by.items():
        dt = float(rs[0]["dt"])
        n = int(key[1])
        tm = sorted(float(r["t_mid"]) for r in rs if r["t_mid"] not in ("", None))
        T = tm[-1] + 0.5 * dt
        t0 = T - n * dt
        out[key] = t0 + (1.0 - float(frac)) * (T - t0)
    return out


def cell_quota(cfg, split, select_case, cls, source="netoff"):
    """records wanted in one (case, split, class) cell for one source (§11).  FIT: the per-case M / S / L quota.
    SELECT: the part's total (tail of the FIT runs: shared equally over the FIT cases; the SELECT case: its own),
    shared equally over the eligible classes.  In-loop SELECT totals cover rounds 1-2 together (halved per round)."""
    el = cfg["classes"]["eligible"]
    if split == "FIT":
        return int(cfg["quotas"]["fit_per_case_per_round"][cls])
    s = cfg["quotas"]["select"]
    if select_case:
        tot = s["select_case_" + ("netoff" if source == "netoff" else "inloop")]
    else:
        nfit = sum(len(v) for v in cfg["split"]["FIT"].values())
        tot = s["tail_" + ("netoff" if source == "netoff" else "inloop")] / float(nfit)
    if source != "netoff":
        tot = tot / 2.0
    return int(round(tot / float(len(el))))


def select_steps(cfg, census_rows, class_col="class"):
    sb, cc = cfg["stage_b"], cfg["classes"]
    drop, need_min, seed = int(sb["drop_first_steps"]), int(sb["min_distinct_steps_per_cell"]), int(sb["seed"])
    rate = int(cfg["stage_c"]["netoff_max_per_step"])
    cuts = tail_cuts(census_rows, cfg["split"]["select_tail_frac"])
    pool, flags = {}, []
    for r in census_rows:
        if r["split"] == "TEST" or int(r["n"]) < drop or r[class_col] not in cc["eligible"]:
            continue
        sp = split_of_step(r, cfg, cuts)
        pool.setdefault((r["case"], sp, r[class_col], r["split"] == "SELECT"), {}).setdefault(
            int(r["third"] or 0), []).append(r)
    out = []
    for (case, sp, cls, selcase), thirds in sorted(pool.items()):
        q = cell_quota(cfg, sp, selcase, cls)
        need = -(-q // rate)
        if sp == "FIT":
            need = max(need, need_min)       # §7.5: at least need_min distinct steps (records per step NOT raised)
        rng = random.Random(sub_seed(seed, case, sp, cls))
        bags = {t: rng.sample(rs, len(rs)) for t, rs in sorted(thirds.items())}
        picked, order = [], 0
        while len(picked) < need and any(bags.values()):
            for t in sorted(bags):
                if bags[t] and len(picked) < need:
                    picked.append((bags[t].pop(), order))
                    order += 1
        n_avail = sum(len(rs) for rs in thirds.values())
        if n_avail < need:
            flags.append(dict(case=case, split=sp, cls=cls, available=n_avail, need=need, action="add rungs"))
        for r, o in picked:
            out.append(dict(case=case, flow=r["flow"], kappa0=r["kappa0"], rung=r["rung"], n=r["n"], **{"class": cls},
                            third=r["third"], t_mid=r["t_mid"], split=sp, seed=sub_seed(seed, case, sp, cls),
                            draw_order=o, quota=q, select_case=int(selcase)))
    return out, flags


def netoff_passes(cfg, sel_rows, census_rows):
    """§8 net-off: first gate-open pass + one seeded random among the others; ||d_k|| >= 2 floors"""
    lo = float(cfg["stage_c"]["min_d_over_floor"])
    mx = int(cfg["stage_c"]["netoff_max_per_step"])
    seed = int(cfg["stage_b"]["seed"])
    by = {(r["case"], r["rung"], r["n"]): r for r in census_rows}
    cand_rows = []
    for s in sorted(sel_rows, key=lambda x: int(x["draw_order"])):
        r = by[(s["case"], s["rung"], s["n"])]
        ks = json.loads(r["gate_open_ks"])
        dof = json.loads(r["d_over_floor"])
        rates = json.loads(r["rates"])
        cand = [k for k in ks if dof[k] is not None and dof[k] >= lo]
        if not cand:
            continue
        pick = [(cand[0], "first")]
        rest = cand[1:]
        if rest and mx > 1:
            rng = random.Random(sub_seed(seed, "netoff", s["case"], s["rung"], s["n"]))
            pick.append((rng.choice(rest), "random"))
        for k, why in pick[:mx]:
            cand_rows.append(dict(case=s["case"], rung=s["rung"], n=s["n"], **{"class": s["class"]}, split=s["split"],
                                  k=k, source="net-off", round=0, pick=why, d_over_floor=dof[k], q_phi=rates[k],
                                  seed=sub_seed(seed, "netoff", s["case"], s["rung"], s["n"]), _q=int(s["quota"])))
    out, used = [], {}
    for why in ("first", "random"):              # the cell quota: every selected step's first pass, then the randoms
        for r in cand_rows:
            key = (r["case"], r["split"], r["class"])
            if r["pick"] == why and used.get(key, 0) < r["_q"]:
                used[key] = used.get(key, 0) + 1
                out.append({k: v for k, v in r.items() if k != "_q"})
    return out


def inloop_passes(cfg, passes_rows, twin_class, rnd, case, rung, split_of_n):
    """§8 in-loop, one HERMES run: passes_rows = its passes.csv rows (kind full); twin_class {n: class}; split_of_n(n)"""
    sc, g = cfg["stage_c"], cfg["gate"]
    lo, mx, seed = float(sc["min_d_over_floor"]), int(sc["inloop_max_per_step"]), int(cfg["stage_b"]["seed"])
    hi = float(g["G4_q_upper"])
    by = {}
    for p in passes_rows:
        if p.get("kind") != "full" or str(p.get("net_on")) not in ("1", "True", "true"):
            continue
        n = int(p["step"])
        if twin_class.get(n) not in cfg["classes"]["eligible"] or n < int(cfg["stage_b"]["drop_first_steps"]):
            continue
        d, fl = float(p["d"]), float(p["floor_thr"])
        q = float(p["q_phi"]) if p.get("q_phi") not in (None, "") else None
        if d < lo * fl or q is None or q > hi:
            continue
        by.setdefault(n, []).append((int(p["k"]), d / fl, q))
    out = []
    for n, ps in sorted(by.items()):
        ps.sort()
        pick = [(ps[0], "first")]
        if len(ps) > 1:
            pick.append((ps[-1], "last"))
        mid = ps[1:-1]
        if mid and mx > 2:
            rng = random.Random(sub_seed(seed, "inloop", rnd, case, rung, n))
            pick.append((rng.choice(mid), "random"))
        for (k, dof, q), why in pick[:mx]:
            out.append(dict(case=case, rung=rung, n=n, **{"class": twin_class[n]}, split=split_of_n(n), k=k,
                            source="in-loop", round=rnd, pick=why, d_over_floor=dof, q_phi=q,
                            seed=sub_seed(seed, "inloop", rnd, case, rung, n)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("steps", "netoff"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--census", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default=None)
    ap.add_argument("--class-col", default="class", choices=("class", "class_alt17"))
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config, encoding="utf-8"))
    rows = read_csv(a.census)
    if a.cmd == "steps":
        sel, flags = select_steps(cfg, rows, a.class_col)
        write_csv(os.path.join(a.out, "selected_steps.csv"), sel, SEL_COLS)
        with open(os.path.join(a.out, "selected_steps_flags.json"), "w") as fh:
            json.dump(dict(flags=flags, class_col=a.class_col), fh, indent=1)
        print("stage B: %d steps selected, %d cells flagged (add rungs)" % (len(sel), len(flags)))
        return 0
    sel = read_csv(a.steps)
    ps = netoff_passes(cfg, sel, rows)
    write_csv(os.path.join(a.out, "selected_passes_netoff.csv"), ps, PASS_COLS)
    print("stage C (net-off): %d passes from %d steps" % (len(ps), len(sel)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
