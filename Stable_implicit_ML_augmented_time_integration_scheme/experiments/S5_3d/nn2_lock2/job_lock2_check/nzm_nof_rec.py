"""nzm_nof_rec.py -- Lock 2 check run (Sanaa 11 Nov, late): RECORD-ONLY layer around the branch entry nzm_nof.py.
    <jax py> -B nzm_nof_rec.py <the nof.py arguments, unchanged>
Runs nzm_nof.main(argv) (tree be578786, unchanged) in this process, after adding two record-only wrappers to the live
scheme built by nof (nothing numerical changes: no ledger charge, no state touched, the outputs are only read):
  - outermost wrapper of sch._nn2_corr (net arm): per net call, each field's cell mean of the correction RETURNED to the
    scheme (after the projection), each field's rms, and the raw means the projection removed (nzm.install's on_note);
  - outermost wrapper of sch.step: each field's cell mean of the input state at the first step and of the accepted state
    after every step -> drift = mean_f(u_n) - mean_f(u_first).
Device reductions are queued without a host sync; they are read once, after the run.  Written to
<arm dir>/zm/zm_net_calls.csv, zm_state_means.csv, zm_record.json (+ check 4 from nof's own passes.csv).
Record only: the exit code is nzm_nof's."""
import csv
import json
import os
import sys

CODE = os.path.join(os.environ["S5_CODE_ROOT"], "experiments", "S5_3d", "nn2_lock2", "code")
sys.path.insert(0, CODE)
import nzm_nof  # noqa: E402  (puts the tree first on sys.path, nof's dir, nzm)
import nzm  # noqa: E402
import nof_core as K  # noqa: E402

FIELDS = ("rho", "mx", "my", "mz", "E")
PRE = ("phi_pre_floor", "phi_pre_theta")
ST = dict(calls=[], states=[], pending=None, dirs=[], installs=0)


def _fm(xp, a):
    r = nzm._rows(xp.real(a))
    return xp.mean(r, axis=1), xp.sqrt(xp.mean(r * r, axis=1))


_install0 = nzm.install


def _install_rec(sch, xp=None, on_note=None):
    def note(m, c2):
        ST["pending"] = m                                  # device array, no sync
        if on_note is not None:
            on_note(m, c2)
    return _install0(sch, xp, on_note=note)


nzm.install = _install_rec                                 # the RHEM3 subclass calls nzm.install(self)
_kinstall0 = K.install


def _kinstall_rec(sch, rec, *a, **k):
    sch = _kinstall0(sch, rec, *a, **k)
    ST["installs"] += 1
    xp = sch.p.xp
    if getattr(sch, "pass_net", None) is not None:
        corr1 = sch._nn2_corr

        def _nn2_corr(*aa, **kk):
            ST["pending"] = None
            c = corr1(*aa, **kk)
            try:
                m, r = _fm(xp, c)
                ST["calls"].append(dict(step=rec.step_i, solve=(rec.cur or {}).get("solve"), pass_row=len(rec.passes),
                                        mean=m, rms=r, raw=ST["pending"], install=ST["installs"]))
            except Exception as ex:                        # noqa: BLE001  record only
                ST.setdefault("errors", []).append("corr: %s" % ex)
            return c
        sch._nn2_corr = _nn2_corr
    step1 = sch.step

    def step(S, dt, tight=False):
        try:
            if not ST["states"]:
                m0, q0 = _fm(xp, S["u"])
                ST["states"].append(dict(step=-1, t=float(S["t"]), mean=m0, rms=q0))
        except Exception as ex:                            # noqa: BLE001  record only
            ST.setdefault("errors", []).append("step in: %s" % ex)
        S2, r = step1(S, dt, tight=tight)
        try:
            m, q = _fm(xp, S2["u"])
            ST["states"].append(dict(step=len(ST["states"]) - 1, t=float(S2["t"]), mean=m, rms=q))
        except Exception as ex:                            # noqa: BLE001  record only
            ST.setdefault("errors", []).append("step out: %s" % ex)
        return S2, r
    sch.step = step
    return sch


K.install = _kinstall_rec
import nof  # noqa: E402

_arm_dir0 = nof.arm_dir


def _arm_dir(*a, **k):
    d = _arm_dir0(*a, **k)
    ST["dirs"].append(d)
    return d


nof.arm_dir = _arm_dir


def _h(v):
    import numpy as np
    return None if v is None else [float(x) for x in np.asarray(v).ravel()]


def _check4(p):
    if not os.path.isfile(p):
        return dict(note="no passes.csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    on = lambda r: r["net_on"] == "1"  # noqa: E731
    pre = [r for r in rows if r["stop"] in PRE]
    return dict(n_pass_rows=len(rows), n_net_on=sum(on(r) for r in rows),
                n_gate_open=sum(r["gate_open"] == "1" for r in rows),
                n_pre_stops=len(pre), pre_kinds={k: sum(r["stop"] == k for r in pre) for k in PRE},
                n_pre_on_gate_open_no_net=sum(r["gate_open"] == "1" and not on(r) for r in pre),
                n_net_where_pre_fired=sum(on(r) for r in pre),
                n_net_on_gate_closed=sum(on(r) and r["gate_open"] != "1" for r in rows),
                n_violations_net_eq_gate_and_not_pre=sum(on(r) != (r["gate_open"] == "1" and r["stop"] not in PRE)
                                                         for r in rows),
                rule="test_nof (2): net_on = gate_open and not pre-test; pre-test stops on gate-open passes with no net")


def write(rc):
    if not ST["installs"] or not ST["dirs"]:
        return
    d = os.path.join(ST["dirs"][0], "zm")
    os.makedirs(d, exist_ok=True)
    calls = []
    for i, c in enumerate(ST["calls"]):
        m, r, w = _h(c["mean"]), _h(c["rms"]), _h(c["raw"])
        row = dict(call=i, step=c["step"], solve=c["solve"], pass_row=c["pass_row"], install=c["install"])
        for j, f in enumerate(FIELDS[:len(m)]):
            row.update({"mean_%s" % f: m[j], "rms_%s" % f: r[j], "mean_over_rms_%s" % f: (abs(m[j]) / r[j] if r[j] else None),
                        "raw_mean_%s" % f: (w[j] if w else None)})
        calls.append(row)
    cols = ["call", "step", "solve", "pass_row", "install"] + ["%s_%s" % (k, f) for f in FIELDS for k in
                                                              ("mean", "rms", "mean_over_rms", "raw_mean")]
    K.write_csv(os.path.join(d, "zm_net_calls.csv"), calls, cols)
    sts = []
    m0 = _h(ST["states"][0]["mean"]) if ST["states"] else None
    for s in ST["states"]:
        m, q = _h(s["mean"]), _h(s["rms"])
        row = dict(step=s["step"], t=s["t"])
        for j, f in enumerate(FIELDS[:len(m)]):
            row.update({"mean_%s" % f: m[j], "drift_%s" % f: m[j] - m0[j], "rms_%s" % f: q[j],
                        "drift_over_rms_%s" % f: ((m[j] - m0[j]) / q[j] if q[j] else None)})
        sts.append(row)
    K.write_csv(os.path.join(d, "zm_state_means.csv"), sts, ["step", "t"] + ["%s_%s" % (k, f) for f in FIELDS for k in
                                                                         ("mean", "drift", "rms", "drift_over_rms")])
    nf = len(m0) if m0 else 0
    rec = dict(rc=rc, arm_dir=ST["dirs"][0], n_net_calls_recorded=len(calls), n_scheme_installs=ST["installs"],
               projection_installed=bool(calls) and all(c["raw_mean_%s" % FIELDS[0]] is not None for c in calls),
               max_abs_mean_c={f: max([abs(c["mean_%s" % f]) for c in calls], default=None) for f in FIELDS[:nf]},
               max_mean_over_rms_c={f: max([c["mean_over_rms_%s" % f] or 0.0 for c in calls], default=None) for f in FIELDS[:nf]},
               max_abs_raw_mean_c={f: max([abs(c["raw_mean_%s" % f] or 0.0) for c in calls], default=None) for f in FIELDS[:nf]},
               n_steps_recorded=max(len(sts) - 1, 0),
               max_abs_drift={f: max([abs(s["drift_%s" % f]) for s in sts], default=None) for f in FIELDS[:nf]},
               final_drift={f: (sts[-1]["drift_%s" % f] if sts else None) for f in FIELDS[:nf]},
               max_abs_drift_over_rms={f: max([abs(s["drift_over_rms_%s" % f] or 0.0) for s in sts], default=None)
                                       for f in FIELDS[:nf]},
               record_errors=ST.get("errors", [])[:20], check4=_check4(os.path.join(ST["dirs"][0], "passes.csv")),
               rule="record only; means are plain cell means per field (fields on axis 0); drift vs the first step's input")
    K.wjson(os.path.join(d, "zm_record.json"), rec)


if __name__ == "__main__":
    rc = 1
    try:
        rc = nzm_nof.main(sys.argv[1:])
    finally:
        try:
            write(rc)
        except Exception as ex:                            # noqa: BLE001  record only: never changes the rc
            print("[nzm_nof_rec] record write failed: %s: %s" % (type(ex).__name__, ex), flush=True)
    sys.exit(rc)
