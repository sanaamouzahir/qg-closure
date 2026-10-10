set -e; cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E30_case_breadth; [ -L results ] || { echo results-not-a-symlink >&2; exit 4; }
mkdir -p code; cat > code/e30_job.slurm.deploytmp <<'__EOF_E30__'
#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --nice=1000
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E30_case_breadth/logs/%x.%j.log
# E30 case-breadth chain (lane R1).  Submit FROM code/:  sbatch -J e30_<tag> --export=ALL,E30_CASES=<c1:c2> e30_job.slurm
# mit_preemptable (coordinator 2026-10-10: R1 <= 2 GPUs there, L40S pinned; nice 1000 and at most ONE R1 preemptable job at a time (coordinator 2026-10-10 15:50)).  Preemption REQUEUES this job: entries are
# atomic per process and skip-if-done (e30_gpu.py), attempts capped at 4.  ONE FRESH PYTHON PROCESS PER ENTRY.
# Work left -> ONE successor (afterany), generation cap 12.  GPU visibility asserted before any entry.  No scancel/scontrol.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GUARD_S=${E15_GUARD_S:-18000}
GEN=${E30_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E30=$D/experiments/E30_case_breadth
PY=$D/env/bin/python
R=$E30/results
cd $E30/code
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  partition ${SLURM_JOB_PARTITION}  gen $GEN  restart ${SLURM_RESTART_COUNT:-0}  E30_CASES=${E30_CASES:-all}"
N=$($PY e30_gpu.py --remaining); NX=$($PY e30_gpu.py --next); echo "== remaining before: $N (next: ${NX:-none})"
# ONE preemptable R1 job at a time: every successor is the single chain e30_P (all cases; entry claims prevent double runs)
if [ -n "$NX" ] && [ "${N:-0}" -gt 0 ] && [ "$GEN" -lt 12 ] && [ -z "$(squeue -u $USER -h -n e30_P -t PD)" ]; then
  j=$(sbatch --parsable --nice=1000 -J e30_P --export=ALL,E30_GEN=$((GEN+1)),E30_CASES= --dependency=afterany:${SLURM_JOB_ID} e30_job.slurm)     && echo "== successor $j" && echo "$j e30_P gen $((GEN+1)) $(date)" >> $R/JOBS
fi
$PY -c "import jax; d = jax.devices()[0]; assert d.platform == \"gpu\", d; print(\"== GPU visible to JAX:\", d.device_kind)" || { echo "== NO GPU visible to JAX: refusing to run"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
sha256sum e30_gpu.py e30_job.slurm ../results/OURS/config.json ../../E27_order4_recovery/code/{o1_gate.py,o1_gpu.py,e27_gpu.py,e25_guard_band_copy.py} ../../E27_order4_recovery/results/O1/sets/pe_pfloor.json $D/experiments/E26_linear_weights_fair/code/e26_gpu.py
last=""
while true; do
  el=$(( $(date +%s) - E15_JOB_T0 )); [ $el -gt $E15_GUARD_S ] && { echo "== guard reached"; break; }
  e=$($PY e30_gpu.py --next)
  [ -z "$e" ] && break
  if [ "$e" = "$last" ]; then echo "== $e not recorded after its run (checkpointed, crashed or refused): stop this job"; break; fi
  echo "== entry $e  $(date)"; $PY e30_gpu.py --entry "$e"; echo "== entry $e exit $?  $(date)"
  last=$e
done
N=$($PY e30_gpu.py --remaining); echo "== remaining after: $N  $(date)"
exit 0
__EOF_E30__
mv -f code/e30_job.slurm.deploytmp code/e30_job.slurm
mkdir -p code; cat > code/e30_tables.py.deploytmp <<'__EOF_E30__'
"""E30 tables (laptop, no jax): per-case ladders of our scheme, RK3 at h and h/2, the corrected split, and cost at equal
error through E27's code/o1_cost_equal.py (imported unmodified; its module paths pointed at E30's results).
    python e30_tables.py   -> report/E30_tables.md, report/E30_cost_equal_error.md
Errors: scheme norm (per field / max|u_ref field|, RMS over every cell of the box, RMS over the 5 fields) vs E30's own RK3
h_RK3/4 reference at the window end K = 400 h_RK3 (or at the last checkpoint reached)."""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E30 = os.path.dirname(HERE)
RES = os.path.join(E30, "results")
OURS = os.path.join(RES, "OURS", "entries")
COMP = os.path.join(RES, "GATE", "e26_comparators", "entries")
REP = os.path.join(E30, "report")
K = 400
NAMES = {"B2_64": "blast 64³", "BLOBcm_64": "shocked cloud 64³", "KHr_64": "Kelvin–Helmholtz 64³",
         "TGVm_64": "Taylor–Green P3 64³", "SLABprm_64": "slab with pressure 64³",
         "KHm_64": "Kelvin–Helmholtz 64³ (largest-Mach state)", "BLOBcr_64": "shocked cloud 64³ (late, lowest-stiffness state)"}
LADDER = [1, 2, 5, 10, 20, 50, 100]


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def g(x, f="%.3g"):
    return f % x if isinstance(x, (int, float)) and not isinstance(x, bool) else "—"


def ours_rows(case):
    out = []
    for M in LADDER:
        rec = None
        for p in glob.glob(os.path.join(OURS, "NEW__%s__x%d__*.json" % (case, M))):
            rec = load(p)
        if rec is None:
            continue
        r = rec["row"]
        e = {int(k): v for k, v in (r.get("errs") or {}).items()}
        ss = r.get("steps") or []
        t = r.get("totals") or {}
        last = max(e) if e else None
        fs = sum(int(s.get("n_f") or 0) for s in ss)
        ws = sum(float(s.get("wall_s") or 0) for s in ss)
        bands = sum(1 for s in ss if (s.get("band") or {}).get("fired"))
        out.append({"M": M, "status": r.get("status"), "completed": r.get("completed"),
                    "fail_at": r.get("failed_at_interval"), "fail_reason": r.get("fail_reason"),
                    "errK": e.get(K), "elast": (last, e.get(last)) if last else None,
                    "f_start": t.get("f_raw_start"), "f_steps": fs, "f_total": t.get("f_raw_total"),
                    "w_start": t.get("wall_start_s"), "w_steps": ws, "w_total": t.get("wall_total_s"),
                    "clauses": t.get("clauses"), "refusals": t.get("guard_refusals"), "bands": bands,
                    "steps_done": t.get("steps_done"), "steps_planned": t.get("steps_planned"),
                    "passes": t.get("passes"), "inner": t.get("inner_its"), "cap_hits": t.get("inner_cap_hits"),
                    "maxG": t.get("max_G_over_G0_accepted"), "node": rec.get("node"), "partition": rec.get("partition"),
                    "error": r.get("error")})
    return out


def comp(case):
    rk = load(os.path.join(COMP, "RK3__%s.json" % case))
    rh = load(os.path.join(COMP, "RK3H__%s.json" % case))
    ref = load(os.path.join(COMP, "REF__%s.json" % case))
    spl = []
    for M in LADDER:
        s = load(os.path.join(COMP, "SPL__%s__x%d.json" % (case, M)))
        if s:
            r = s["row"]
            e = {int(k): v for k, v in (r.get("errs") or {}).items()}
            spl.append((M, r.get("status"), e.get(K), (r.get("totals") or {}).get("f_calls"),
                        (r.get("totals") or {}).get("wall_total_s"), (r.get("totals") or {}).get("substeps"),
                        r.get("dt_max_at_t0_over_h")))
    sf = load(os.path.join(COMP, "SPLF__%s.json" % case))
    return rk and rk["row"], rh and rh["row"], ref and ref["row"], spl, sf and sf["row"]


SCHEME = ("our scheme: provisional base (pe_pfloor weights, 6c heat block in temperature form, E1 + guard + floor band, "
          "deterministic GPU reductions; %s), linear reconstruction weights; RK3 start over the first interval")
FAMDESC = {"b": "shock family: chord rebuilt every pass, guard 1e-2", "gt": "smooth family: chord at u_n, guard 1e-3"}


def run_rows():
    """One ALL_RUNS row per recorded cell (ours, RK3, split, diagnostics) -> report/E30_run_rows.md."""
    L = ["| # | date | case (Δx) | scheme | Δt (M × unit; absolute) | simulation time | compared against | why | what it does "
         "| what it checks | result | cost: f-calls | cost: wall | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(glob.glob(os.path.join(OURS, "*.json")) + glob.glob(os.path.join(RES, "VAR", "entries", "*.json"))):
        rec = load(p)
        if not rec:
            continue
        r = rec["row"]
        eid = rec["entry_id"]
        parts = eid.split("|")
        case, M = parts[1], int(parts[2][1:])
        h = r.get("h_rk3") or 0.0
        t = r.get("totals") or {}
        e = {int(k): v for k, v in (r.get("errs") or {}).items()}
        last = max(e) if e else None
        arm = r.get("arm") or parts[3]
        st = r.get("status")
        res = ("completed; error at %d h %s; clauses %s; refusals %s" % (K, g(e.get(K)), t.get("clauses"), t.get("guard_refusals"))
               if r.get("completed") else "%s at step %s (%s); last error %s at %s h; clauses %s" % (
                   st, r.get("failed_at_interval"), r.get("fail_reason"), g(e.get(last)) if last else "—", last, t.get("clauses")))
        why = ("diagnostic arm '%s' (one change vs the cell)" % parts[3]) if parts[0] == "VAR" else "case breadth: largest guarded step"
        L.append("| E30/%s | %s | %s (1/64) | %s | %d × h_RK3; %.4e | t0 %.6g, %s of %s steps | E30 RK3 h/4 reference; RK3 at h; corrected split | %s | march of the window K = %d h_RK3 | no failed guarded step, finite; error at K | %s | %s (start %s, steps %s) | %.1f s (start %.1f, steps %.1f) | %s |" % (
            eid.replace("|", "/"), (rec.get("finished_utc") or "")[5:10], NAMES.get(case, case),
            SCHEME % FAMDESC.get(arm, arm), M, M * h, r.get("t0") or 0, t.get("steps_done"), t.get("steps_planned"), why, K,
            res, t.get("f_raw_total"), t.get("f_raw_start"), t.get("f_raw_steps"), t.get("wall_total_s") or 0,
            t.get("wall_start_s") or 0, t.get("wall_steps_s") or 0, "pass" if r.get("completed") else "fail"))
    open(os.path.join(REP, "E30_run_rows.md"), "w", encoding="utf-8", newline=chr(10)).write(chr(10).join(L) + chr(10))


def main():
    L = ["# E30 case breadth — tables (generated by code/e30_tables.py)", "", __doc__.split("\n")[0], "",
         "Our scheme = provisional base (pe_pfloor weights, 6c heat preconditioner in temperature form, E1 + guard + floor "
         "band; blast family: chord rebuilt every pass, guard 1e-2; smooth flows: chord at u_n, guard 1e-3). "
         "f, wall = start interval / scheme steps / total (raw f calls; wall s on one L40S).", ""]
    for case, name in NAMES.items():
        rows = ours_rows(case)
        rk, rh, ref, spl, sf = comp(case)
        if not rows and not rk and not ref:
            continue
        h = (ref or rk or {}).get("h_rk3")
        L += ["## %s (h_RK3 = %s, window %d h_RK3)" % (name, g(h, "%.4e"), K), ""]
        if ref:
            L.append("Reference (RK3 at h/4): %s, wall %s s." % (ref.get("status"), g(ref.get("wall_total_s"), "%.0f")))
        rkK = rhK = refest = None
        if rk:
            x = [r for r in rk.get("rows", []) if r.get("c") == K]
            rkK = x[0] if x else None
            L.append("RK3 at h_RK3: %s; error at K %s; %s f, %s s." % (
                rk.get("status"), g(rkK and rkK.get("err")), rkK and rkK.get("f_calls_cum"), g(rkK and rkK.get("wall_cum_s"), "%.1f")))
        if rh:
            rhK = (rh.get("errs") or {}).get(str(K), (rh.get("errs") or {}).get(K))
            # errors are against the h/4 reference: e(h)/e(h/2) = (1 - 4^-p)/(2^-p - 4^-p) = 2^p + 1, so p = log2(R - 1);
            # the reference's own error e_ref = e(h/2) / (2^p - 1)  (coordinator correction 2026-10-10 15:50)
            R = rkK["err"] / rhK if (rkK and rhK and rkK.get("err")) else None
            p = math.log2(R - 1) if (R and R > 1) else None
            refest = rhK / (2 ** p - 1) if (p and p > 0) else None
            conv = refest is not None and p is not None and p > 0.5
            L.append("RK3 at h_RK3/2: error at K %s; ratio e(h)/e(h/2) = %s, corrected RK3 order log2(R − 1) = %s; reference error "
                     "estimate e(h/2)/(2^p − 1) = %s%s." % (g(rhK), g(R, "%.2f"), g(p, "%.2f"), g(refest),
                                                           "" if conv else " — **REFERENCE NOT CONVERGED: no error-based "
                                                           "numbers for this case**"))
            if not conv:
                refest = float("inf")
        L += ["", "| M | Δt | status | steps | error at K (or last) | pair order (reference-limited when the smaller error < 10 × the reference error estimate) | f start / steps / total | wall start / steps / total | clauses | refusals / band | passes / inner (cap hits) | max ‖G‖/‖G0‖ accepted |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        prev = None
        for r in rows:
            e = r["errK"]
            po = (math.log(e / prev[1]) / math.log(r["M"] / prev[0])) if (e and prev) else None
            pos = ("%d→%d: %.2f%s" % (prev[0], r["M"], po, " (reference-limited)" if (refest and prev[1] < 10 * refest)
                                      else "") if po is not None else "—")
            st = r["status"] if r["status"] == "ok" else "%s (step %s: %s)" % (r["status"], r["fail_at"], r["fail_reason"])
            if str(r["status"]).startswith("error"):
                st += " " + str(r.get("error"))[:120]
            L.append("| %d | %s | %s | %s/%s | %s | %s | %s / %s / %s | %s / %s / %s | %s | %s / %s | %s / %s (%s) | %s |" % (
                r["M"], g(h * r["M"] if h else None, "%.3e"), st, r["steps_done"], r["steps_planned"],
                g(e) if e else ("%s at %s h" % (g(r["elast"][1]), r["elast"][0]) if r["elast"] else "—"), pos,
                r["f_start"], r["f_steps"], r["f_total"], g(r["w_start"], "%.1f"), g(r["w_steps"], "%.1f"),
                g(r["w_total"], "%.1f"), r["clauses"], r["refusals"], r["bands"], r["passes"], r["inner"], r["cap_hits"],
                g(r["maxG"])))
            if e and r["status"] == "ok":
                prev = (r["M"], e)
        if spl:
            L += ["", "Corrected split: | M | status | error at K | f | wall s | substeps | its max step at t0 / h |", "|---|---|---|---|---|---|---|"]
            for M, st, e, f, w, ns, dm in spl:
                L.append("| %d | %s | %s | %s | %s | %s | %s |" % (M, st, g(e), f, g(w, "%.1f"), ns, g(dm, "%.2f")))
        if sf:
            L.append("Split at its own largest step: %s, error at K %s, %s f, %s s, mean step %s h." % (
                sf.get("status"), g(sf.get("err_T_end")), (sf.get("totals") or {}).get("f_calls"),
                g((sf.get("totals") or {}).get("wall_total_s"), "%.1f"), g(sf.get("mean_dt_over_h"), "%.2f")))
        L.append("")
    os.makedirs(REP, exist_ok=True)
    open(os.path.join(REP, "E30_tables.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("written report/E30_tables.md")
    run_rows()
    # cost at equal error: E27's module, unmodified, paths redirected
    sys.path.insert(0, os.path.join(os.path.dirname(E30), "E27_order4_recovery", "code"))
    import o1_cost_equal as CE
    CE.RES = RES
    CE.OUT = os.path.join(REP, "E30_cost_equal_error.md")
    CE.CASES = {c: (n, K) for c, n in NAMES.items()}
    CE.SETS = (("OURS", "pe_pfloor + T-form 6c (provisional base)"),)
    CE.main()


if __name__ == "__main__":
    main()
__EOF_E30__
mv -f code/e30_tables.py.deploytmp code/e30_tables.py
chmod +x code/*.sh code/*.slurm 2>/dev/null || true
sha256sum code/e30_job.slurm code/e30_tables.py
