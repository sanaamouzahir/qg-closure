"""fbs.py -- the 3-D fallback study, one job (spec experiments/S5_3d/spec/FALLBACK_STUDY_3D_spec.md v1, 1 Nov 2026).
Decisions and deviations: ../LOG.md.

Question A (switch A, rhem3 OPTIONS['substep_net']): does the in-loop pass net (NN2) help INSIDE the sub-step fallback?
Question B (the e_prev cascade) was closed without a GPU (LOG section 1, code/fb_1b_nogpu.py): every attempt-0 rejection
after a fallback is at a rate above 1 and the full-dt Picard map diverges there, so a history cannot help; B is not built.

Per cell, ONE march = the recorded run of job 27483236's arm picard_loop1 (the new in-loop net 66884ca4 in the loop, rules
g7, switch A OFF), so every formula step starts from the same state as that job (paired; checked step by step against
its done file and items).  At every formula step i, from the state S_i and the scheme state the step reads (c3d.HIDDEN),
three arms replay the production step as paid (c3d.completed_step: counted on its own ledger + 1 warm-up + median of 3
device-synced replays, feature builds excluded from the wall):
  plain_picard            no net (c3d.completed_step net=None)                       = 27483236 completed.picard
  picard_nn2              the net in the three-step passes, switch A off              = 27483236 completed.picard_nn2
  picard_nn2_substep_net  the same + switch A on: the net also in the sub-step fallback solves
and the error of each completed state vs the SAME reference u_ref (RK3 from u_n at h_RK3 / 4, c3d.reference).  Newton and
RK3 are NOT re-run: the report reads them from 27483236's items (reuse, never re-implement).
Outputs (folder rule <what>/<campaign>/<sub>, one folder per arm):
  json/fallback_study_3d/<arm>/items/<cell>__step<i>.json, json/fallback_study_3d/march/<cell>.json (the march's per-step
  kinds + the pairing check); the report (fbs_report.py) writes md/, csv/, png/ under the same campaign.

    <jax python> -B fbs.py run    --out OUT --cell CELL --net DIR --expect-sha SHA [--old OLD_OUT] [--arms a,b,c]
    <jax python> -B fbs.py report --out OUT --old OLD_OUT                     (no jax; fbs_report.py)
OLD_OUT = job 27483236's output root (run_highq); CELL = hq:<case>:<M> (c3d.parse_cell) or toy:<name>:<i> (tests).
Exit: 0 ok; 1 an item failed (written as .failed.json, the run goes on); 2 refused (net sha mismatch, no old done file)."""
import argparse
import os
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
C3D_CODE = os.path.join(S5, "cost_like_1d", "code")
for _d in (SI, os.path.join(S5, "code"), C3D_CODE, CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402

import c3d as C  # noqa: E402  (sets the XLA deterministic flag and S5_SOLVE_TOL before any jax import, as c3d.py)

CAMPAIGN = "fallback_study_3d"
OLD_CAMPAIGN = C.CAMPAIGN                    # job 27483236's campaign folder (cost_breakeven_3d_like_1d)
OLD_ARM = "picard_loop1"                     # its arm with the new in-loop net
ARMS = ("plain_picard", "picard_nn2", "picard_nn2_substep_net")
ARM_WORDS = {"plain_picard": "plain Picard (no net)",
             "picard_nn2": "Picard + NN2 (net in the three-step passes)",
             "picard_nn2_substep_net": "Picard + NN2, net also in the sub-step fallback"}
ARM_SPEC = {"plain_picard": dict(net=False, substep_net="off"),
            "picard_nn2": dict(net=True, substep_net="off"),
            "picard_nn2_substep_net": dict(net=True, substep_net="on")}
CELLS = ("hq:KHr_64:30", "hq:KHr_64:40", "hq:TGVL_64:50", "hq:KHr_64:25")   # spec 2: 3 slow-sub-step cells + the control
NET_SHA = "66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab"   # spec 1A: verified at job start
PAIR_TOL = 0.0                               # the paired arms must equal 27483236's numbers exactly (same code, same GPU)


def say(msg):
    print("[fbs %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def item_path(out, arm, cell, i):
    return os.path.join(out, "json", CAMPAIGN, arm, "items", "%s__step%d.json" % (C.cell_tag(cell), int(i)))


def march_path(out, cell):
    return os.path.join(out, "json", CAMPAIGN, "march", "%s.json" % C.cell_tag(cell))


def old_item(old, cell, i):
    p = os.path.join(old, "json", OLD_CAMPAIGN, OLD_ARM, "items", "%s__step%d.json" % (C.cell_tag(cell), int(i)))
    return C.load(p) if (old and os.path.exists(p)) else None


def old_done(old, cell):
    p = os.path.join(old, "json", OLD_CAMPAIGN, OLD_ARM, "done", "%s.json" % C.cell_tag(cell))
    return C.load(p) if (old and os.path.exists(p)) else None


def _same(a, b):
    """exact equality of two stored numbers, NaN-safe (L016): two non-finite values are 'same' only if both are NaN"""
    if C._fin(a) and C._fin(b):
        return abs(float(a) - float(b)) <= PAIR_TOL * max(1.0, abs(float(b)))
    return (not C._fin(a)) and (not C._fin(b)) and a is not None and b is not None


def pair_item(arm, comp, ref, oi):
    """the replay of a paired arm against 27483236's item of the same step: e_ref, the reference's own error, kind and
    the counted ledger must be equal.  None when there is nothing to pair with (switch-A arm, or no old item)"""
    key = {"plain_picard": "picard", "picard_nn2": "picard_nn2"}.get(arm)
    if key is None or oi is None:
        return None
    oc = ((oi.get("completed") or {}).get(key)) or {}
    nk = lambda d: {k: v for k, v in (d or {}).items() if not k.endswith("|kappa")}   # noqa: E731
    r = dict(e_ref_new=comp.get("e_ref"), e_ref_old=oc.get("e_ref"), kind_new=comp.get("kind"), kind_old=oc.get("kind"),
             ref_own_new=ref.get("e_ref_own"), ref_own_old=(oi.get("reference") or {}).get("e_ref_own"))
    r["e_ref_equal"] = _same(r["e_ref_new"], r["e_ref_old"])
    r["ref_equal"] = _same(r["ref_own_new"], r["ref_own_old"])
    r["kind_equal"] = r["kind_new"] == r["kind_old"]
    r["counts_equal"] = nk(comp.get("counts")) == nk(oc.get("counts"))
    r["paired"] = bool(r["e_ref_equal"] and r["ref_equal"] and r["kind_equal"] and r["counts_equal"])
    return r


def run(a):
    arms = [x for x in (a.arms.split(",") if a.arms else ARMS)]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        raise C.Refused("unknown arm(s) %s (offered %s)" % (bad, ", ".join(ARMS)))
    if C.parse_cell(a.cell)[0] != "toy":                 # the study cells: the study's net and job 27483236, never
        if a.expect_sha != NET_SHA:                      # defaulted (L026: a missing --expect-sha must not pass)
            raise C.Refused("--expect-sha must be the study net's sha256 %s (got %s)" % (NET_SHA, a.expect_sha))
        if not a.old:
            raise C.Refused("--old (job 27483236's output root) is required for %s" % a.cell)
    if not a.expect_sha:
        raise C.Refused("--expect-sha required")
    net, ninfo = C.load_net(a.net, a.expect_sha)
    if ninfo["sha256"] != a.expect_sha:                  # the full sha, not a prefix (spec 1A: STOP)
        raise C.Refused("net %s: weights sha256 %s, expected %s" % (a.net, ninfo["sha256"], a.expect_sha))
    if ninfo["variant"] != "picard":
        raise C.Refused("net %s is %s, the study needs the Picard-target in-loop net" % (a.net, ninfo["variant"]))
    od = old_done(a.old, a.cell)
    if a.old and od is None:
        raise C.Refused("%s: no done record of job 27483236's arm %s under %s" % (a.cell, OLD_ARM, a.old))
    mp = march_path(a.out, a.cell)
    cx = C.context(a.cell, C.setup_root(a.out))
    cx["cell"] = a.cell
    nform = cx["Nt"] - 3
    todo = [(arm, i) for i in range(nform) for arm in arms if not os.path.exists(item_path(a.out, arm, a.cell, i))]
    if os.path.exists(mp) and not todo:
        say("run %s: SKIP (done)" % a.cell)
        return 0
    say("run %s: dt %.4g, %d formula steps, %d items to do, net %s %s, arms %s" % (
        a.cell, cx["dt"], nform, len(todo), ninfo["name"], ninfo["sha256"][:12], ",".join(arms)))
    import jax.numpy as jnp
    norm = cx["prob"].norm
    enorm = lambda v: float(jnp.linalg.norm(jnp.ravel(v)))      # noqa: E731
    grab = C.Grab(sel=())                    # the recorder of the recorded run (kappa per row, as 27483236's march)
    sch = C.make_scheme(cx, net, grab)       # switch A OFF: the recorded march of arm picard_loop1
    box = {"hid": None, "prev": None, "kinds": []}
    errs = []
    step0 = sch.step

    def step_hook(S, dt, tight=False):
        box["hid"] = C.hidden_of(sch)
        return step0(S, dt, tight=tight)
    sch.step = step_hook

    def on_formula(i, S_hist, S_new, srec, att):
        prev = box["prev"]
        box["prev"] = srec.get("kind")
        counts = C.step_total(srec)
        row = dict(i=int(i), kind=srec.get("kind"), completed=C.completed_kind(srec), after_fallback=prev ==
                   "three_step_substep_fallback", counts=counts)
        if od is not None:
            ps = [x for x in od.get("per_step", []) if int(x.get("i", -1)) == int(i)]
            row["paired_with_27483236"] = bool(ps and ps[0].get("kind") == row["kind"] and ps[0].get("counts") == counts)
        box["kinds"].append(row)
        want = [arm for arm in arms if not os.path.exists(item_path(a.out, arm, a.cell, i))]
        if not want:
            return
        h = float(cx["dt"])
        oi = old_item(a.old, a.cell, i)
        t0 = time.time()
        try:
            uref, refinfo = C.reference(cx, S_hist["u"], float(S_hist["t"]), h, norm)
        except Exception as e:                           # noqa: BLE001
            errs.append((i, "reference: %s: %s" % (type(e).__name__, e)))
            say("  step %d: REFERENCE FAILED %s" % (i, errs[-1][1]))
            return
        for arm in want:
            spec = ARM_SPEC[arm]
            t1 = time.time()
            try:
                own = (srec, S_new) if arm == "picard_nn2" else (None, None)   # the arm the march ran: replay = record
                comp = C.completed_step(cx, net if spec["net"] else None, S_hist, h, box["hid"], None, uref, norm, enorm,
                                        own[0], own[1], substep_net=spec["substep_net"], detail=True)
                it = dict(cell=a.cell, case=cx["case"], arm=arm, arm_words=ARM_WORDS[arm], step=int(i), dt=h,
                          t=float(S_hist["t"]), words=cx["words"], h_rk3=cx["h_rk3"], N=cx["N"],
                          net=ninfo if spec["net"] else None, substep_net=spec["substep_net"], device=C.device(),
                          host=C.socket.gethostname(), utc=C.utc(), march_step_kind=srec.get("kind"),
                          prev_step_kind=prev, after_fallback=bool(prev == "three_step_substep_fallback"),
                          points=int(np.prod(S_hist["u"].shape[1:])), n_vec=int(S_hist["u"].size), reference=refinfo,
                          completed=comp, pairing=pair_item(arm, comp, refinfo, oi), wall_measure_s=time.time() - t1)
                C.dump(item_path(a.out, arm, a.cell, i), it)
                stale = item_path(a.out, arm, a.cell, i) + ".failed.json"    # an earlier attempt's failure (requeue)
                if os.path.exists(stale):
                    os.replace(stale, stale[:-len(".json")] + ".superseded")
                pr = it["pairing"]
                say("  step %d %s: %s, e_ref %s%s (%.0f s)" % (
                    i, arm, comp.get("kind"), comp.get("e_ref"),
                    "" if pr is None else (", paired" if pr["paired"] else ", NOT PAIRED %s" % pr), time.time() - t1))
            except Exception as e:                       # noqa: BLE001  (recorded, the run goes on)
                errs.append((i, "%s %s: %s" % (arm, type(e).__name__, e)))
                C.dump(item_path(a.out, arm, a.cell, i) + ".failed.json", dict(error=traceback.format_exc()[-3000:]))
                say("  step %d %s: FAILED %s" % (i, arm, errs[-1][1]))
        say("  step %d: %.0f s" % (i, time.time() - t0))

    t0 = time.time()
    res = C.march_with(cx, sch, grab, on_formula)
    del sch.step
    ncomp = len(box["kinds"])
    C.dump(mp, dict(cell=a.cell, case=cx["case"], dt=cx["dt"], words=cx["words"], status=res["status"],
                    fail_reason=res.get("fail_reason"), n_formula_planned=nform, n_formula_completed=ncomp,
                    per_step=box["kinds"], paired_with_27483236=(None if od is None else all(
                        x.get("paired_with_27483236") for x in box["kinds"]) and ncomp == len(od.get("per_step", []))),
                    old_out=a.old, net=ninfo, arms=arms, errors=errs, wall_run_s=time.time() - t0, utc=C.utc(),
                    device=C.device()))
    say("run %s: march %s, %d formula steps, paired with 27483236: %s, %d error(s) (%.0f s)" % (
        a.cell, res["status"], ncomp, None if od is None else all(x.get("paired_with_27483236") for x in box["kinds"]),
        len(errs), time.time() - t0))
    return 1 if errs else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("cells", "run", "report"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--old", default=None, help="job 27483236's output root (run_highq): pairing + Newton / RK3")
    ap.add_argument("--cell", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--arms", default=None, help="comma list (default: all three)")
    a = ap.parse_args(argv)
    if a.cmd == "cells":
        for c in CELLS:
            print(c)
        return 0
    if not a.out:
        print("--out required", file=sys.stderr)
        return 2
    try:
        if a.cmd == "report":
            import fbs_report as FR
            return FR.report(a.out, a.old)
        if not (a.cell and a.net):
            raise C.Refused("run needs --cell and --net")
        return run(a)
    except C.Refused as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
