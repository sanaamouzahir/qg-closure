"""truth_run.py -- ONE truth run (TRUTH_RUNS_SPEC.md) = grid_study.run() (UNCHANGED: every grid-study output, bit for bit)
plus the truth recorders, attached from outside (grid_study.py is not edited):
  * Tier 1 / Tier 2 every step (rec_steps.make_step_recorder): ARK3 is subclassed so each step records the state at its
    START with the f(u_n) ARK3 already computed (no extra f); Tier 2 every 2 steps if it costs > 10 % of a step (measured on
    steps 2-4 of the segment, recorded).  Streams go to steps/chunk_*.npz (flushed at the end and before every
    checkpoint (grid_study's checkpoint stamps ckpt.npy with sha_file, which is wrapped), so a requeue loses nothing and
    duplicates nothing) and are assembled into steps.npz at the end (one row per step).  The sample states (incl. the final one) are recorded too (stream 'sample').
  * Tier 3 at the sample times (rec_fields.make_field_recorder): appended to the spectra function, so the arrays land in
    spectra.npz with the samples, are checkpointed with them and resume with them.
  * Tier 4: >= 20 common full-state times (KH 30), incl. t = 0, t0, mid, end and, for TG, t/t_c = 1, 2, 3, 4, 5, 8, 9, 12
    when reached (nearest common step; the times actually used are recorded).  Added to the schedule's full_fields; every
    grid and step size lands on them (base-step multiples).  256^3: full state + restrictions to 128^3 and 64^3 at all
    of them (a superset of the spec's 'full at 5').
  * D runs: --frac (partial window, D3 / D4), --integrator rk3 --rk3-substeps m (D4: SSP-RK3 at dt_N / m <= h_RK3,
    asserted after the build), --solve-tol (D5; asserted against the solver module's value).  E runs: truth_cases.
  * manifest.json (spec G) per run, from truth_manifest.

    <jax py> -B truth_run.py run --case KH --N 64 --out OUT [--dt-factor 0.5] [--frac 0.1] [--integrator rk3
                                 --rk3-substeps m] [--solve-tol 1e-14] [--max-steps K] [--nan-at K] [--retry-guard]
    python -B truth_run.py plan --out OUT        (no jax: every run of the campaign: steps, samples, Tier 4 times)
Exit codes: as grid_study (0 ok, 3 guard / guard-skipped, 2 refused).
"""
import argparse
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

TIER4_N = {"TG": 20, "KH": 30}
TG_TC_MULTIPLES = (1, 2, 3, 4, 5, 8, 9, 12)
TIER2_BUDGET = 0.10
FULL_AT_MOST = {256: 5, 512: 5}      # spec C4: at 256^3 the full state at 5 Tier 4 times, restrictions at all of them
PROBES = [(0.125, 0.125, 0.125), (0.375, 0.125, 0.625), (0.625, 0.375, 0.125), (0.875, 0.625, 0.375),
          (0.125, 0.875, 0.875), (0.5, 0.5, 0.5), (0.25, 0.25, 0.75), (0.75, 0.75, 0.25)]


def say(msg):
    print("[truth_run %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def run_tag(case, N, dtx, frac=1.0, integrator="ark3", solve_tol=None):
    import truth_cases as TC
    for r in TC.campaign(("P1", "P2", "P3")):
        if (r["case"], r["N"], r["dtx"], r["frac"], r["integrator"], r["solve_tol"]) == (case, N, dtx, frac, integrator,
                                                                                         solve_tol):
            return r["name"]
    sfx = []
    if frac != 1.0:
        sfx.append(("f%g" % frac).replace(".", "p"))
    if integrator != "ark3":
        sfx.append(integrator)
    if solve_tol is not None:
        sfx.append(("tol%g" % solve_tol).replace("-", "m"))
    return "%s_N%d_dtx%s%s" % (case, N, ("%g" % dtx).replace(".", "p"), ("_" + "_".join(sfx)) if sfx else "")


# ------------------------------------------------------------------------------------------------ schedule (pure)
def tier4_base(gs, case, fam):
    """Tier 4 times as indices of the 32^3 base steps (common to every grid and step size) + their labels"""
    b = gs.schedule(case, 32, 1.0)
    b1, b2 = b["n_spin"], b["n_win"]
    nt = b1 + b2
    n4 = TIER4_N[fam]
    idx = {int(round(i * nt / float(n4 - 1))): "even" for i in range(n4)}
    idx.update({0: "t=0", b1: "t0 (end of spin-up)", b1 + b2 // 2: "mid window", nt: "end"})
    if fam == "TG" and case in ("TGV", "TGC", "E1", "E2", "E5"):
        import truth_cases as TC
        for m in TG_TC_MULTIPLES:
            t = m * TC.TC if case in ("TGV", "TGC", "E5") else m * (1 / (2 * math.pi)) / TC.E_CASES[case]["params"]["V0"]
            if t > gs.CASES[case]["T"] + 1e-12:
                continue
            t0 = gs.CASES[case]["t0"]
            i = int(round(t / b["dt_spin"])) if t <= t0 else b1 + int(round((t - t0) / b["dt_win"]))
            idx[min(max(i, 0), nt)] = "t/t_c = %d" % m
    return dict(sorted(idx.items())), b


def make_truth_schedule(gs, orig, case, fam):
    """gs.schedule replacement: the original schedule + the Tier 4 times (as full_fields and samples)"""
    t4, b = tier4_base(gs, case, fam)

    def schedule(c, N, dt_factor=1.0):
        s = orig(c, N, dt_factor)
        if c != case:
            return s
        r = s["n_spin"] // b["n_spin"]
        assert r * b["n_spin"] == s["n_spin"] and r * b["n_win"] == s["n_win"], "not nested"
        ff = dict(s["full_fields"])
        known = set(ff.values())
        extra = [i for i in t4 if i * r not in known]
        ro = {}
        nmax = FULL_AT_MOST.get(N)
        if nmax is not None:                       # 4 original full times + the (nmax - 4) labelled / middle extras
            lab = [i for i in extra if t4[i] != "even"] or extra
            keep = set(sorted(lab, key=lambda i: abs(i - extra[len(extra) // 2]))[:max(0, nmax - len(known))])
            ro = {i * r: "tier4_b%05d" % i for i in extra if i not in keep}
            extra = [i for i in extra if i in keep]
        for i in extra:
            ff["tier4_b%05d" % i] = i * r
        s = dict(s, full_fields=ff, samples=sorted(set(s["samples"]) | set(ff.values()) | set(ro)))
        s["n_samples"] = len(s["samples"])
        s["tier4"] = {str(i * r): lab for i, lab in t4.items()}
        s["restrict_only"] = {str(k): v for k, v in ro.items()}
        return s
    return schedule


def plan(out):
    """every run of the campaign (no jax): steps, samples, Tier 4 times, sizes"""
    import grid_study as gs
    import truth_cases as TC
    TC.register(gs, out)
    rows = []
    for r in TC.campaign(("P1", "P2", "P3")):
        fam = TC.family(r["case"])
        sch = make_truth_schedule(gs, gs.schedule, r["case"], fam)(r["case"], r["N"], r["dtx"])
        n = sch["n_total"] if r["frac"] == 1.0 else int(round(r["frac"] * sch["n_total"]))
        rows.append(dict(r, n_steps=n, n_total=sch["n_total"], dt=sch["dt_win"], n_samples=len([k for k in sch["samples"]
                                                                                             if k <= n]),
                         n_tier4=len([k for k in sch["full_fields"].values() if k <= n]),
                         t_end=gs.time_of(sch, n), state_GB=5 * r["N"] ** 3 * 8 / 1e9))
    return rows


# ------------------------------------------------------------------------------------------------ the recorders
# rec_steps keys whose grid-study namesake (scalars.json) has a DIFFERENT definition: renamed on the rec_steps side, so a
# name never carries two definitions (test_truth_run checks every remaining shared name is numerically identical)
S_RENAME = {"enstrophy": "enstrophy_half_spectral",        # <|omega|^2>/2 spectral vs grid study <|omega|^2> FD
            "eps_num": "eps_num_spectral", "vorticity_max": "vorticity_max_spectral",
            "heat_flux_max": "heat_flux_max_spectral",
            "T_rms": "T_rms_raw", "p_rms": "p_rms_raw", "rho_rms": "rho_rms_raw"}   # sqrt<q^2> vs the grid study's std
DERIVATIVES = {"scalars.json (grid study)": "2nd-order central differences, periodic",
               "steps.npz (rec_steps, Tier 1/2)": "Fourier spectral D = i k, Nyquist mode zeroed",
               "spectra.npz Tier 3 profiles / budgets / pdfs (rec_fields)": "2nd-order central differences, periodic",
               "spectra.npz shell spectra (grid study)": "spectral (enstrophy_spectrum, enstrophy_spectral); E_dilatational "
                                                         "of the 2nd-order dilatation"}


def rename_meta(m):
    m = dict(m)
    for k in ("units", "tier", "cadence"):
        if isinstance(m.get(k), dict):
            m[k] = {S_RENAME.get(a, a): v for a, v in m[k].items()}
    if isinstance(m.get("items"), dict):
        m["items"] = {i: [S_RENAME.get(a, a) for a in ks] for i, ks in m["items"].items()}
    m["renamed"] = dict(S_RENAME)
    return m


def _load(name):
    try:
        return __import__(name)
    except ImportError as ex:                       # a recorder not delivered: every one of its items is 'missing'
        say("recorder module %s not importable: %s" % (name, ex))
        return None


class Hook:
    """every-step stream (start-of-step states, from the ARK3 subclass) + sample stream (the sample states)"""

    def __init__(self, jax, np, out, step_fn, sch, n_done):
        self.jax, self.np, self.out = jax, np, out
        self.fn = step_fn                      # (fn_t1, fn_t12) jitted, or None
        self.tmap = {}                         # time of step k (exact float, as run() passes it) -> k
        for k in range(sch["n_total"] + 1):
            self.tmap[_time_of(sch, k)] = k
        self.buf, self.sbuf = [], []
        self.stride2, self.decided, self.cost = 1, False, {}
        self.dir = os.path.join(out, "steps")
        os.makedirs(self.dir, exist_ok=True)
        self.n_chunk = len(glob.glob(os.path.join(self.dir, "chunk_*.npz")))
        self._t_step = []
        self.n_done = n_done
        self.tier = {}                               # {key: 1 | 2} from rec_steps meta (set by the runner)
        # the Tier 2 stride is decided ONCE per run and kept across segments (a requeue never changes the cadence):
        # forced by TRUTH_TIER2_STRIDE, else read from tier2_decision.json, else measured on this segment's steps 2-3
        self.dfile = os.path.join(out, "tier2_decision.json")
        forced = os.environ.get("TRUTH_TIER2_STRIDE")
        if forced:
            self.stride2, self.decided = int(forced), True
            self.cost = dict(tier2_stride=self.stride2, rule="forced by TRUTH_TIER2_STRIDE=%s" % forced)
        elif os.path.exists(self.dfile):
            self.cost = json.load(open(self.dfile))
            self.stride2, self.decided = int(self.cost["tier2_stride"]), True

    def on_step(self, un, fun, t, h, step_wall=None):
        if self.fn is None:
            return
        k = self.tmap.get(t)
        if k is None:
            k = min(self.tmap.items(), key=lambda kv: abs(kv[0] - t))[1]
        t2 = (k % self.stride2 == 0)
        rec = (self.fn[1] if t2 else self.fn[0])(un, fun, h)
        self.buf.append((k, t, t2, rec))

    def on_sample(self, u, fu, dt):
        if self.fn is None:
            return
        self.sbuf.append(self.fn[1](u, fu, dt))

    def measure(self, un, fun, h, step_s):
        """C0: Tier 2 cost against the step (one-off, synced)"""
        if self.fn is None or self.decided:
            return
        jax = self.jax
        ts = {}
        for lab, f in (("t1", self.fn[0]), ("t12", self.fn[1])):
            jax.block_until_ready(f(un, fun, h))
            t1 = time.perf_counter()
            for _ in range(3):
                jax.block_until_ready(f(un, fun, h))
            ts[lab] = (time.perf_counter() - t1) / 3.0
        tier2 = max(0.0, ts["t12"] - ts["t1"])
        self.stride2 = 2 if tier2 > TIER2_BUDGET * step_s else 1
        self.cost = dict(step_s=step_s, tier1_s=ts["t1"], tier1_plus_2_s=ts["t12"], tier2_over_step=tier2 / step_s,
                         tier2_stride=self.stride2,
                         rule="Tier 2 every step if its cost <= %g of a step, else every 2 steps (spec C0)" % TIER2_BUDGET)
        self.decided = True
        json.dump(self.cost, open(self.dfile, "w"), indent=1)
        say("Tier 2 cost %.3g s vs step %.3g s -> every %d step(s)" % (tier2, step_s, self.stride2))

    def flush(self, tag="s"):
        np = self.np
        if not self.buf and not self.sbuf:
            return
        host = self.jax.device_get([r for _, _, _, r in self.buf])
        sh = self.jax.device_get(self.sbuf)
        arrs = {}
        for stream, rows, meta in (("t1", [(k, t, h) for (k, t, t2, _), h in zip(self.buf, host)], None),
                                   ("t2", [(k, t, h) for (k, t, t2, _), h in zip(self.buf, host) if t2], None)):
            if not rows:
                continue
            common = set.intersection(*[set(h) for _, _, h in rows])
            if stream == "t1":                       # the Tier 1 keys only (by the recorder's own tier map)
                keys = sorted(k for k in common if self.tier.get(k, 1) == 1) if self.tier else sorted(common)
            else:
                keys = sorted(k for k in common if self.tier.get(k, 2) == 2) if self.tier else sorted(common)
            arrs[stream + "__step"] = np.array([k for k, _, _ in rows], dtype=np.int64)
            arrs[stream + "__t"] = np.array([t for _, t, _ in rows])
            for key in keys:
                arrs[stream + "__" + key] = np.stack([np.asarray(h[key]) for _, _, h in rows])
        if sh:
            for key in sorted(sh[0]):
                arrs["sample__" + key] = np.stack([np.asarray(h[key]) for h in sh])
        p = os.path.join(self.dir, "chunk_%06d.npz" % self.n_chunk)
        np.savez(p + ".tmp.npz", **arrs)
        os.replace(p + ".tmp.npz", p)
        self.n_chunk += 1
        self.buf, self.sbuf = [], []


def _time_of(sch, k):
    c_t0 = sch["n_spin"] * sch["dt_spin"]
    return k * sch["dt_spin"] if k <= sch["n_spin"] else c_t0 + (k - sch["n_spin"]) * sch["dt_win"]


def assemble_steps(np, out, tier_of):
    """steps/chunk_*.npz -> steps.npz: per stream, sorted by step, one row per step (a redone step after a requeue: the
    last written row is kept; it is bit-identical by the resume rule)"""
    ch = sorted(glob.glob(os.path.join(out, "steps", "chunk_*.npz")))
    streams, samples = {}, {}
    for p in ch:
        with np.load(p) as z:
            for s in ("t1", "t2"):
                if s + "__step" not in z.files:
                    continue
                d = streams.setdefault(s, {})
                ks = z[s + "__step"]
                for j, k in enumerate(ks):
                    d[int(k)] = {n[len(s) + 2:]: z[n][j] for n in z.files if n.startswith(s + "__")}
            for n in z.files:
                if n.startswith("sample__"):
                    samples.setdefault(n[8:], []).append(z[n])
    out_arr = {}
    for s, d in streams.items():
        ks = sorted(d)
        if not ks:
            continue
        keys = set.intersection(*[set(d[k]) for k in ks])         # every row of a stream carries its keys
        for key in sorted(keys):
            if key in ("step", "t"):
                out_arr["%s_%s" % (s, key)] = np.array([d[k][key] for k in ks])
            elif (s == "t1" and tier_of.get(key, 1) == 1) or (s == "t2" and tier_of.get(key, 2) == 2):
                out_arr["%s__%s" % (s, key)] = np.stack([d[k][key] for k in ks])
    for key, parts in samples.items():
        out_arr["sample__" + key] = np.concatenate(parts, axis=0)
    np.savez(os.path.join(out, "steps.npz"), **out_arr)
    return out_arr


# ------------------------------------------------------------------------------------------------ one run
def run(a):
    import numpy as np
    import jax
    import grid_study as gs
    import truth_cases as TC
    from integrators.baseline import ark3 as A3
    case, N = a.case, int(a.N)
    fam = TC.family(case)
    work_cases = os.path.join(a.out, "_truth_cases")
    if case in TC.E_CASES:
        TC.register(gs, work_cases, names=[case])
    if case not in gs.CASES:
        say("REFUSED: unknown case %s" % case)
        return 2
    if a.solve_tol is not None:                           # D5: the solver module read S5_SOLVE_TOL at import
        from integrators.rhs import jaxfluids_heat as JH
        if abs(JH.SOLVE_TOL - a.solve_tol) > 1e-30:
            say("REFUSED: solver tolerance %g != requested %g (S5_SOLVE_TOL must be set before import)" % (
                JH.SOLVE_TOL, a.solve_tol))
            return 2
    tag = run_tag(case, N, a.dt_factor, a.frac, a.integrator, a.solve_tol)
    if a.integrator == "rk3" and int(a.rk3_substeps) == 0:      # D4 auto: h_RK3 from one build of this case at N
        cx0, _, _ = gs.build(case, N, os.path.join(a.out, "_hrk3_" + tag))
        h0 = float(cx0.S.h_rk3)
        s0 = gs.schedule(case, N, a.dt_factor)
        a.rk3_substeps = int(math.ceil(max(s0["dt_spin"], s0["dt_win"]) / h0 * (1.0 + 1e-9)))
        say("D4: h_RK3 %.6g -> %d RK3 steps per ARK3 step" % (h0, a.rk3_substeps))
        del cx0
    orig_schedule, orig_make_diag, orig_sha, orig_A3 = gs.schedule, gs.make_diag, gs.sha_file, A3.ARK3
    tsched = make_truth_schedule(gs, orig_schedule, case, fam)
    dtf = a.dt_factor / (a.rk3_substeps if a.integrator == "rk3" else 1)
    sch = tsched(case, N, dtf)
    n_target = sch["n_total"] if a.frac == 1.0 else int(round(a.frac * sch["n_total"]))   # absolute end step
    gtag = "%s_N%d_dtx%s" % (case, N, ("%g" % dtf).replace(".", "p"))     # the directory grid_study.run() writes
    out_root = os.path.join(a.out, "_gs_" + tag) if gtag != tag else a.out
    rdir = os.path.join(out_root, gtag)
    os.makedirs(rdir, exist_ok=True)
    ck = os.path.join(rdir, "work", "ckpt.json")
    n_done, n_rows0 = 0, 0
    if os.path.exists(ck):
        _c = json.load(open(ck))
        if _c.get("schedule_key") == [sch["n_spin"], sch["n_win"], sch["dt_spin"], sch["dt_win"]]:
            n_done, n_rows0 = int(_c["k"]), len(_c["rows"])
    # grid_study's --max-steps counts from the resume point: the partial window (D3 / D4) is an ABSOLUTE end step
    max_steps = a.max_steps
    if a.frac != 1.0:
        left = max(0, n_target - n_done)
        max_steps = left if max_steps is None else min(max_steps, left)
    sm = _load(os.environ.get("TRUTH_REC_STEPS", "rec_steps"))       # override: laptop tests with stub recorders only
    fm = _load(os.environ.get("TRUTH_REC_FIELDS", "rec_fields"))
    st = dict(hook=None, fmeta=None, smeta=None, h_rk3=None, cx=None, sample_i=n_rows0)
    prm = TC.params(case)

    def make_diag(cx, c, NN):
        scal, spec, meta = orig_make_diag(cx, c, NN)
        g, R = float(cx.gas[0]), float(cx.gas[1])
        cj = cx.S.case
        mu = float(cj["material_properties"]["transport"]["dynamic_viscosity"]["value"])
        k0 = float(cj["material_properties"]["transport"]["thermal_conductivity"]["value"].split(":")[1].split("*")[0])
        st["h_rk3"] = float(cx.S.h_rk3)
        rho_ic = np.asarray(cx.S.u[0])                     # the t = 0 state (analytic IC; also on a resume)
        p_s, p_f = dict(prm), dict(prm)
        if fam == "KH":
            p_s["rho0"] = 0.5 * (float(rho_ic.max()) + float(rho_ic.min()))   # Vreman 1996: (rho1 + rho2) / 2, from the IC
            p_f["rho0"] = float(rho_ic.max())                                  # rec_fields: rho_cold (histogram ranges)
        st["rho0"] = dict(rec_steps=p_s.get("rho0"), rec_fields=p_f.get("rho0"))
        if sm is not None:
            if hasattr(sm, "totals_ref"):
                p_s["ref"] = sm.totals_ref(jax.numpy, cx.S.u, (g, R))        # C1 drift from t = 0
            f, m = sm.make_step_recorder(jax.numpy, NN, (g, R), mu, k0, fam, PROBES, **p_s)
            m = rename_meta(m)
            st["smeta"] = m

            def fr(u, fu, dt, t2):
                return {S_RENAME.get(k, k): v for k, v in f(u, fu, dt, tier2=t2).items()}
            st["hook"] = Hook(jax, np, rdir, (jax.jit(lambda u, fu, dt: fr(u, fu, dt, False)),
                                              jax.jit(lambda u, fu, dt: fr(u, fu, dt, True))), sch, n_done)
            st["hook"].tier = dict(m.get("tier") or {})
        else:
            st["hook"] = Hook(jax, np, rdir, None, sch, n_done)
        ffn = None
        if fm is not None:
            ff, m = fm.make_field_recorder(jax.numpy, NN, (g, R), mu, k0, fam, **p_f)
            st["fmeta"] = m
            ffn = ff                                        # jitted by rec_fields
            stat = m.get("static") or {}
            np.savez(os.path.join(rdir, "tier3_static.npz"), **{k: np.asarray(v) for k, v in stat.items()})

        def scal2(u, dt, fu):
            st["hook"].on_sample(u, fu, dt)
            st["last"] = (u, fu)                            # record() calls scal(uu, dt, f(uu)) then spec(uu): same uu
            return scal(u, dt, fu)

        def spec2(u):
            i = st["sample_i"]                       # record() runs at the samples in order: this is sample i
            st["sample_i"] = i + 1
            kk = sch["samples"][i] if i < len(sch["samples"]) else None
            name = (sch.get("restrict_only") or {}).get(str(kk))
            if name:                                 # Tier 4 at 256^3 without the full state: the restrictions only
                for m_ in gs.RESTRICT_TO:
                    if m_ < NN:
                        np.save(os.path.join(rdir, "field_%s_restricted%d.npy" % (name, m_)),
                                np.asarray(jax.device_get(gs.restrict(u, m_))))
            o = dict(spec(u))
            if ffn is not None:
                lu = st.get("last")
                extra = ffn(u, lu[1] if (lu is not None and lu[0] is u) else None)
                for k, v in extra.items():                  # a key the grid study already writes: its copy is kept
                    if k in o:
                        st.setdefault("dup", set()).add(k)
                    else:
                        o[k] = v
            return o
        return scal2, spec2, meta

    def sha_file(p):
        if str(p).endswith("ckpt.npy") and st["hook"] is not None:
            st["hook"].flush("ck")                  # before the checkpoint stamp: nothing recorded is lost on requeue
        return orig_sha(p)

    class RecARK3(orig_A3):
        def __init__(self, prob, *aa, **kk):
            super().__init__(prob, *aa, **kk)
            self._cap, self._nstep = None, 0

        def _f(self, u, t):
            r = super()._f(u, t)
            if self._cap is None:
                self._cap = r
            return r

        def step(self, un, t, h):
            self._cap = None
            t1 = time.perf_counter()
            u1 = super().step(un, t, h)
            self._nstep += 1
            hk = st["hook"]
            if hk is not None:
                if 2 <= self._nstep <= 3 and not hk.decided:
                    jax.block_until_ready(u1)
                    if self._nstep == 3:
                        hk.measure(un, self._cap, h, time.perf_counter() - t1)
                hk.on_step(un, self._cap, t, h)
            return u1

    class RecRK3(RecARK3):
        """D4: SSP-RK3 (integrators/baseline/rk3.py, Shu-Osher form) at dt <= h_RK3, counted like the comparator (f x 3)"""

        def __init__(self, prob, *aa, **kk):
            super().__init__(prob, *aa, **kk)
            from integrators.baseline import rk3 as RK
            self._RK = RK
            self._step = jax.jit(lambda u, dt: RK.ssp_rk3_step(prob._f, u, dt))

        def step(self, un, t, h):
            if st["h_rk3"] is not None and h > st["h_rk3"] * (1 + 1e-12):
                raise RuntimeError("D4: RK3 step %g > h_RK3 %g (raise --rk3-substeps)" % (h, st["h_rk3"]))
            self._cap = self.p._f(un)                # the recorder's f(u_n): one extra f, not charged (diagnostic)
            t1 = time.perf_counter()
            u1 = self._step(un, h)
            self.c["n_f"] += 3
            self.c["n_steps"] += 1
            self._RK.count_step(self.led, int(un.size))
            self._nstep += 1
            hk = st["hook"]
            if hk is not None:
                if 2 <= self._nstep <= 3 and not hk.decided:
                    jax.block_until_ready(u1)
                    if self._nstep == 3:
                        hk.measure(un, self._cap, h, time.perf_counter() - t1)
                hk.on_step(un, self._cap, t, h)
            return u1

    gs.schedule, gs.make_diag, gs.sha_file = tsched, make_diag, sha_file
    A3.ARK3 = RecRK3 if a.integrator == "rk3" else RecARK3
    t0 = time.perf_counter()
    try:
        ga = argparse.Namespace(out=out_root, case=case, N=N, dt_factor=dtf, max_steps=max_steps, nan_at=a.nan_at,
                                retry_guard=a.retry_guard)
        rc = gs.run(ga)
    finally:
        gs.schedule, gs.make_diag, gs.sha_file, A3.ARK3 = orig_schedule, orig_make_diag, orig_sha, orig_A3
    hk = st["hook"]
    if hk is not None:
        hk.flush("end")
    tier_of = (st["smeta"] or {}).get("tier", {})
    if os.path.isdir(os.path.join(rdir, "steps")):
        assemble_steps(np, rdir, tier_of)
    info = dict(spec="TRUTH_RUNS_SPEC.md (11 Nov 2026)", run=tag, n_target=n_target, case=case, family=fam, N=N, dt_factor=a.dt_factor,
                dt_factor_effective=dtf, frac=a.frac, max_steps=max_steps, integrator=a.integrator,
                rk3_substeps=a.rk3_substeps if a.integrator == "rk3" else None, h_rk3=st["h_rk3"],
                solve_tol_requested=a.solve_tol, solve_tol_module=_solve_tol(), params=prm,
                restrict_only=sch.get("restrict_only"), case_words=gs.CASES[case]["words"], d_note=TC.D_NOTE if case in TC.E_CASES else None,
                e_assumption=TC.E_ASSUMED.get(case), tier4=sch.get("tier4"), probes=PROBES,
                tier2_cost=(hk.cost if hk is not None else None), seeds="none (deterministic ICs, no random numbers)",
                precision="float64 scalars / spectra / profiles / states; float32 slices only",
                recorders={"rec_steps": getattr(sm, "__file__", None), "rec_fields": getattr(fm, "__file__", None)},
                derivatives=DERIVATIVES, renamed_rec_steps_keys=S_RENAME, rho0=st.get("rho0"),
                tier3_duplicates_dropped=sorted(st.get("dup", ())), gs_dir=rdir, wall_s_this_call=time.perf_counter() - t0, rc=rc)
    json.dump(info, open(os.path.join(rdir, "truth_info.json"), "w"), indent=1, default=str)
    res = json.load(open(os.path.join(rdir, "result.json"))) if os.path.exists(os.path.join(rdir, "result.json")) else {}
    reached = res.get("status") == "ok" and int(res.get("steps_done", -1)) >= n_target
    if rc == 0 and reached and a.max_steps is None:      # the campaign's done marker (a requeue skips this run)
        json.dump(dict(run=tag, dir=rdir, steps_done=res["steps_done"], n_target=n_target, utc=time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime())), open(os.path.join(rdir, "truth_done.json"), "w"))
    try:
        import truth_manifest as TM
        man = TM.write(rdir, st["smeta"], st["fmeta"], info)
        say("manifest: %d items present, %d missing" % (len(man["present"]), len(man["missing"])))
    except Exception as ex:                          # noqa: BLE001  the manifest never hides a run result
        say("manifest FAILED: %s: %s" % (type(ex).__name__, ex))
        rc = rc or 4
    if gtag != tag:                                   # a pointer from the campaign name to the grid-study directory
        json.dump(dict(run=tag, dir=rdir), open(os.path.join(a.out, tag + ".where.json"), "w"))
    return rc


def _solve_tol():
    m = sys.modules.get("integrators.rhs.jaxfluids_heat")
    return getattr(m, "SOLVE_TOL", None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--case", required=True)
    r.add_argument("--N", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--dt-factor", type=float, default=1.0)
    r.add_argument("--frac", type=float, default=1.0)
    r.add_argument("--integrator", choices=("ark3", "rk3"), default="ark3")
    r.add_argument("--rk3-substeps", type=int, default=1, help="0 = auto from h_RK3 (one extra build)")
    r.add_argument("--solve-tol", type=float, default=None)
    r.add_argument("--max-steps", type=int, default=None)
    r.add_argument("--nan-at", type=int, default=None)
    r.add_argument("--retry-guard", action="store_true")
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        for row in plan(a.out):
            print(json.dumps(row))
        return 0
    if a.solve_tol is not None:
        os.environ["S5_SOLVE_TOL"] = repr(a.solve_tol)     # before the solver module is imported (sfc chain: setdefault)
    import sfc  # noqa: F401  FIRST, exactly as grid_study.main (XLA flags, S5_SOLVE_TOL; asserts jax not yet imported)
    import jax
    jax.config.update("jax_enable_x64", True)
    import grid_study as gs
    try:
        return run(a)
    except gs.Refused as ex:
        say("REFUSED: %s" % ex)
        return 2


if __name__ == "__main__":
    sys.exit(main())
