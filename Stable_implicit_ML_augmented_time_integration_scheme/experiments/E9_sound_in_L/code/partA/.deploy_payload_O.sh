set -e; mkdir -p /orcd/pool/005/sanaamz/E9/partA_O/entries; mkdir -p ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/code/partA ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/logs/partA_O/slurm; [ -e ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results/partA_O ] || ln -s /orcd/pool/005/sanaamz/E9/partA_O ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results/partA_O; [ -L ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results/partA_O ] || { echo results-not-a-symlink >&2; exit 4; }; cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L
mkdir -p code/partA; cat > code/partA/e9aO_gpu.py.deploytmp <<'__EOF_E9AO__'
"""E9 Part A, scheme O on the seeded plane waves (coordinator order 2026-10-06; separate job, results/partA_O).
Imports jax -> Slurm GPU jobs only, NEVER the login node (--remaining / --groups / --ready do not import jax).

Scheme O = the earlier scheme exactly as E8's fair-control entries: e8_paths.cfg(e8_paths.CTL, tau_P=1e-6) run by
e8_scheme.Step6 (slope and top rung evaluated at u^P, constant top-rung weight 7/1440, exact-L SBDF2 predictor solved to
tau_P = 1e-6, heat-only preconditioner, S0 stop, slope FD with c = 1e-7), marched by e8_worker.run_march.  All E8 code is
imported READ-ONLY.  The waves are Part A's states (results/partA/states, built by job 25088263's A1 build group) and
M = y / y1_arnoldi from Part A's build entries; nothing of Part A is written.
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e9a_gpu as A  # noqa: E402  (pure python at import; jax only inside A._jax_imports)

RES_O = os.path.join(A.E9, "results", "partA_O")
ENT_O = os.path.join(RES_O, "entries")
LOGS_O = os.path.join(A.E9, "logs", "partA_O")
Y_O = (0.5, 1.0, 1.5, 2.0, 2.5)
STEPS_O = 20


def plan():
    return [("O_n%d" % n, ["O|n%d|y%s" % (n, A.ytag(y)) for y in Y_O]) for n in A.NS]


def epath(eid):
    return os.path.join(ENT_O, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def remaining():
    return sum(0 if done(e) else 1 for _, ents in plan() for e in ents)


def build_ok(n):
    return A.done("A1|build|n%d" % n) and A.load("A1|build|n%d" % n).get("status") == "ok"


def ready():
    """Groups whose Part A wave state is built (and that still have unrecorded entries)."""
    return [g for g, ents in plan() if build_ok(int(g[3:])) and not all(done(e) for e in ents)]


def log(msg):
    os.makedirs(LOGS_O, exist_ok=True)
    with open(os.path.join(LOGS_O, "progress.log"), "a") as fh:
        fh.write("%s %s\n" % (A._now(), msg))
    print(msg, flush=True)


def write(eid, row):
    os.makedirs(ENT_O, exist_ok=True)
    rec = {"entry_id": eid, "row": A.WK._py(row), "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": A._now(),
           "scheme": "O = e8_paths.cfg(CTL, tau_P=1e-6) via e8_scheme.Step6 (E8 fair-control configuration)",
           "slope": "FD (c = 1e-7)"}
    p = epath(eid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


def run_O(cx, n, y):
    P = A.P
    b = A.load("A1|build|n%d" % n)
    y1, y1l, cfl = b["y1_arnoldi"], b["y1_lin"], b["CFL_ac_RK3"]
    M = y / y1
    c = P.cfg(P.CTL, tau_P=1e-6)
    eid = "O|n%d|y%s" % (n, A.ytag(y))
    e = {"entry_id": eid, "kind": "MARCH", "h_mult": M, "cfg": c, "nsteps": STEPS_O, "wave": True,
         "section": "E9 A-O", "label": "scheme O, sound wave n=%d y=%g" % (n, y)}
    row, extra = A.WK.run_march(cx, e)
    per = A.summarise_march(row, b["p0"])
    for p_, s in zip(per, row.get("steps") or []):
        p_["stalled"] = s.get("stalled")
    row.update({"n": n, "y_target": y, "y1_arnoldi": y1, "y1_lin": y1l, "M": M, "y_lin": M * y1l, "CFL_ac": M * cfl,
                "CFL_ac_RK3": cfl, "per_step": per, "extra": extra, "cfg_used": c})
    return row


def run_group(g):
    ents = dict(plan())[g]
    n = int(g[3:])
    if all(done(e) for e in ents) or not build_ok(n):
        return
    guard = float(os.environ.get("E9AO_GUARD_S", "19800"))
    tj = float(os.environ.get("E9AO_JOB_T0", time.time()))
    A._jax_imports()
    P = A.P
    for k, v in (("RESULTS_DIR", RES_O), ("ENTRIES_DIR", os.path.join(RES_O, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES_O, "histories")), ("STEPS_DIR", os.path.join(RES_O, "steps")),
                 ("ATTEMPTS_DIR", os.path.join(RES_O, "attempts")), ("CLAIMS_DIR", os.path.join(RES_O, "claims")),
                 ("LOGS_DIR", LOGS_O), ("PROGRESS_LOG", os.path.join(LOGS_O, "e8_redirect.log")),
                 ("STOP_FILE", os.path.join(RES_O, "STOP"))):
        setattr(P, k, v)                                   # E8 and Part A files never written
    assert P.CTL["scheme"] == "control" and P.CTL.get("w4", "const") == "const" and P.CTL["stop"] == "S0", P.CTL
    A.E.assert_l40s()
    try:
        cx = A.make_ctx("WAVEn%d" % n, A.GRID)             # reads Part A's state (results/partA/states), read-only
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        for e in ents:
            if not done(e):
                write(e, {"status": "error:context:%s" % type(ex).__name__, "error": A.E.short_error(ex),
                          "traceback": tb[-3000:]})
        return
    for e in ents:
        if done(e):
            continue
        if time.time() - tj > guard:
            log("guard reached before %s: leaving it to the successor job" % e)
            return
        log("start %s" % e)
        p = e.split("|")
        row = A.guarded(run_O, cx, n, float(p[2][1:].replace("p", ".")))
        row.setdefault("unit", cx.unit)
        write(e, row)
        gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--groups", action="store_true")
    ap.add_argument("--ready", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(remaining())
    elif a.groups:
        print(" ".join(g for g, _ in plan()))
    elif a.ready:
        print(" ".join(ready()))
    else:
        run_group(a.group)


if __name__ == "__main__":
    main()
__EOF_E9AO__
mv -f code/partA/e9aO_gpu.py.deploytmp code/partA/e9aO_gpu.py
mkdir -p code/partA; cat > code/partA/e9aO_tables.py.deploytmp <<'__EOF_E9AO__'
"""Scheme O vs the new scheme on the seeded plane waves: one table per n.  Pure python + numpy (no jax).
    python e9aO_tables.py [partA_entries_dir] [partA_O_entries_dir] [out.md]
Amplitude ratio a_{n+1}/a_n of the density Fourier mode of the wave; mean and range over steps >= 3; capped steps are
counted and marked, their ratios are still included.  Scalar rho(iy) (z_L = 0, z_N = iy) for the 16-cell wave:
new = e8_formulas.scalar_roots; O = e6b_cpu.rho(0, iy, pred='sbdf2', w4='const') (E6b scalar model of the earlier
scheme: exact-L SBDF2 predictor, slope and top rung at u^P, constant 7/1440).  Both imported read-only.
Slope = FD (c = 1e-7) in both schemes.
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.dirname(os.path.dirname(HERE))
EXPS = os.path.dirname(E9)
sys.path.insert(0, HERE)
from e9a_gpu import NS, ytag  # noqa: E402
from e9aO_gpu import Y_O  # noqa: E402

ENT_A = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E9, "results", "partA", "entries")
ENT_O = sys.argv[2] if len(sys.argv) > 2 else os.path.join(E9, "results", "partA_O", "entries")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(E9, "results", "partA_O", "tables_O.md")
PRED4 = {"O": (0.955, 0.918, 1.054, 1.47, 2.10), "new": (0.956, 0.914, 0.879, 0.847, 0.812)}


def ld(d, eid):
    p = os.path.join(d, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def rho_funcs():
    try:
        sys.path.insert(0, os.path.join(EXPS, "E8_implicit_slope_first_march", "code"))
        import e8_formulas as FM
        sys.path.insert(1, os.path.join(EXPS, "E6b_stabilised_step", "code"))
        spec = importlib.util.spec_from_file_location("e6b_cpu_ro", os.path.join(EXPS, "E6b_stabilised_step", "code",
                                                                                   "e6b_cpu.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return (lambda y: float(max(abs(r) for r in FM.scalar_roots(0.0, 1j * y))),
                lambda y: float(m.rho(0.0, 1j * y, "sbdf2", "const")))
    except Exception as ex:
        print("rho unavailable: %s" % ex)
        return None, None


def stats(row):
    """(mean, min, max, n_used, capped steps, stalled steps, steps done, max inner, status) over steps >= 3."""
    if row is None:
        return None
    per = row.get("per_step")
    if per is None:
        return {"status": row.get("status")}
    use = [p for p in per if p["step"] >= 3 and p["amp_ratio"] is not None]
    ar = [p["amp_ratio"] for p in use]
    mi = [p["max_inner"] for p in per if p["max_inner"] is not None]
    mp = [p["min_p_over_p0"] for p in per if p.get("min_p_over_p0") is not None]
    return {"mean": sum(ar) / len(ar) if ar else None, "min": min(ar) if ar else None, "max": max(ar) if ar else None,
            "n": len(ar), "capped": sum(1 for p in per if p["capped"]),
            "capped_used": sum(1 for p in use if p["capped"]), "stalled": sum(1 for p in per if p.get("stalled")),
            "done": len(per), "max_inner": max(mi) if mi else None, "passes": [p["passes"] for p in per],
            "minp": (min(mp) - 1.0) if mp else None, "status": row.get("status")}


def fs(s):
    if s is None:
        return "missing"
    if "mean" not in s:
        return str(s.get("status"))
    if s["mean"] is None:
        return "no ratio (%d steps, %s)" % (s["done"], s["status"])
    mark = " **[%d capped]**" % s["capped_used"] if s["capped_used"] else ""
    return "%.4f [%.4f, %.4f]%s" % (s["mean"], s["min"], s["max"], mark)


rn, ro = rho_funcs()
L = ["# Scheme O vs the new scheme on the seeded plane waves (measured; slope = FD (c = 1e-7))", "",
     "Amplitude ratio a_{n+1}/a_n: mean over steps 3-20 [min, max]; [k capped] = k of those steps capped (ratio still "
     "included).  Wave: uniform gas at rest, kappa = 0, 64^3, amplitude 1e-4; y = M * y1 (Arnoldi).", ""]
for n in NS:
    L.append("## n = %d cells per wavelength\n" % n)
    hdr = ["y", "M", "acoustic CFL", "O: amplitude ratio", "new: amplitude ratio"]
    if n == 4:
        hdr += ["O predicted", "new predicted"]
    if n == 16:
        hdr += ["O scalar rho(iy)", "new scalar rho(iy)"]
    hdr += ["O: steps done / capped / stalled / max inner its", "new: steps done / capped / max inner its",
            "O: min p/p0 - 1", "new: min p/p0 - 1"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "---|" * len(hdr))
    for i, y in enumerate(Y_O):
        o = ld(ENT_O, "O|n%d|y%s" % (n, ytag(y)))
        a = ld(ENT_A, "A1|n%d|y%s" % (n, ytag(y)))
        so, sa = stats(o), stats(a)
        ref = o if (o and "M" in o) else a
        cells = ["%g" % y, "%.3f" % ref["M"] if ref and "M" in ref else "-",
                 "%.3f" % ref["CFL_ac"] if ref and "CFL_ac" in ref else "-", fs(so), fs(sa)]
        if n == 4:
            cells += ["%.3f" % PRED4["O"][i], "%.3f" % PRED4["new"][i]]
        if n == 16:
            cells += ["%.4f" % ro(y) if ro else "-", "%.4f" % rn(y) if rn else "-"]

        def cnt(s, stalled):
            if not s or "done" not in s:
                return "-"
            return "%d / %d%s / %s" % (s["done"], s["capped"], (" / %d" % s["stalled"]) if stalled else "",
                                       s["max_inner"])
        cells += [cnt(so, True), cnt(sa, False),
                  "%.3e" % so["minp"] if so and so.get("minp") is not None else "-",
                  "%.3e" % sa["minp"] if sa and sa.get("minp") is not None else "-"]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    for y in Y_O:
        o = ld(ENT_O, "O|n%d|y%s" % (n, ytag(y)))
        if o and o.get("per_step"):
            L.append("- O, y = %g, per step (ratio / passes / inner its per pass / capped / stalled): %s" % (y, " ; ".join(
                "%s/%d/%s/%s/%s" % ("%.4f" % p["amp_ratio"] if p["amp_ratio"] is not None else "-", p["passes"],
                                    "-".join(str(x) for x in p["inner_its_per_pass"]), "C" if p["capped"] else "",
                                    "S" if p.get("stalled") else "") for p in o["per_step"])))
    L.append("")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT + ".tmp", "w", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
os.replace(OUT + ".tmp", OUT)
print("wrote %s" % OUT)
__EOF_E9AO__
mv -f code/partA/e9aO_tables.py.deploytmp code/partA/e9aO_tables.py
mkdir -p code/partA; cat > code/partA/e9aO_chain.slurm.deploytmp <<'__EOF_E9AO__'
#!/bin/bash
#SBATCH -J e9aO_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/logs/partA_O/slurm/%x.%j.log
# E9 Part A, scheme O on the seeded waves (copy of e9a_chain.slurm, names changed).  Submit FROM code/partA:
#   sbatch e9aO_chain.slurm
# Needs Part A's wave states (built by the Part A chain's first group).  If entries remain at start, queues ONE successor
# (afterany; delayed 20 min when no wave state is built yet); generations capped at 15.  Stop: touch
# ../../results/partA_O/STOP.  Never touches the Part A chain, E8 / E8b / E10 files or jobs, or PAUSE_J10.
set -u
export E9AO_JOB_T0=$(date +%s)
export E9AO_GEN=${E9AO_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E9=$D/experiments/E9_sound_in_L
cd $E9/code/partA
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e9aO_chain}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  generation ${E9AO_GEN}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance: sha256 of the E9 Part A payload and the read-only E8 / E6b imports"
sha256sum *.py *.slurm *.sh PROVENANCE*.txt 2>/dev/null
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
sha256sum $D/experiments/E6b_stabilised_step/code/e6b_cpu.py 2>/dev/null
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
STOP=$E9/results/partA_O/STOP
N=$($PY e9aO_gpu.py --remaining)
R=$($PY e9aO_gpu.py --ready)
echo "== unfinished entries: $N   ready groups: ${R:-none}"
if [ ! -e "$STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$E9AO_GEN" -lt 15 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    if [ -n "$R" ]; then BEGIN=""; else BEGIN="--begin=now+20minutes"; fi
    j=$(sbatch --parsable -J $NAME $BEGIN --export=ALL,E9AO_GEN=$((E9AO_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e9aO_chain.slurm) \
      && echo "== successor submitted: $j $BEGIN" && echo "$j gen $((E9AO_GEN+1)) $BEGIN $(date)" >> $E9/results/partA_O/CHAIN_JOBS
  fi
fi
for g in $R; do
  [ -e "$STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E9AO_JOB_T0 ))
  if [ $el -gt ${E9AO_GUARD_S:-19800} ]; then echo "== guard reached before group $g"; break; fi
  echo "== group $g  $(date)"
  $PY e9aO_gpu.py --group $g
  echo "== group $g exit $?  $(date)"
done
$PY e9aO_tables.py || true
N=$($PY e9aO_gpu.py --remaining)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done
  date > $E9/results/partA_O/ALL_DONE
fi
exit 0
__EOF_E9AO__
mv -f code/partA/e9aO_chain.slurm.deploytmp code/partA/e9aO_chain.slurm
mkdir -p code/partA; cat > code/partA/deploy_e9aO.sh.deploytmp <<'__EOF_E9AO__'
#!/bin/bash
# Deploy E9 Part A scheme-O files (copy of deploy_e9a.sh, names changed to partA_O) laptop ->
# ORCD by sha256-checked transfer (LF only).  Usage:  bash deploy_e9aO.sh
# Refuses files with CR bytes or control characters.  Sends heredocs through the WSL socket (orcdw), compares remote
# vs local sha256 of every sent file, exits 1 on mismatch.  Writes each file to a temp name and mv's it into place.
# Never touches anything outside ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/
# {code/partA (O files only), logs/partA_O, results/partA_O} and the pool folder /orcd/pool/005/sanaamz/E9/partA_O.
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/../.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L'
cd "$E"
FILES=(code/partA/e9aO_gpu.py code/partA/e9aO_tables.py code/partA/e9aO_chain.slurm code/partA/deploy_e9aO.sh code/partA/PROVENANCE_O.txt)
P="$L/.deploy_payload_O.sh"
MARK='__EOF_E9AO__'
{
  echo "set -e; mkdir -p /orcd/pool/005/sanaamz/E9/partA_O/entries; mkdir -p $R/code/partA $R/results $R/logs/partA_O/slurm; [ -e $R/results/partA_O ] || ln -s /orcd/pool/005/sanaamz/E9/partA_O $R/results/partA_O; [ -L $R/results/partA_O ] || { echo results-not-a-symlink >&2; exit 4; }; cd $R"
  for f in "${FILES[@]}"; do
    if grep -U -q $'\r' "$f"; then echo "CR bytes in $f" >&2; exit 3; fi
    if LC_ALL=C grep -U -q -P '[\x00-\x08\x0b-\x1f]' "$f"; then echo "control characters in $f" >&2; exit 3; fi
    [ -n "$(tail -c1 "$f")" ] && { echo "no trailing LF in $f" >&2; exit 3; }
    printf 'mkdir -p %s; cat > %s.deploytmp <<%s\n' "$(dirname "$f")" "$f" "'$MARK'"
    cat "$f"
    printf '%s\nmv -f %s.deploytmp %s\n' "$MARK" "$f" "$f"
  done
  echo "chmod +x code/partA/*.sh code/partA/*.slurm 2>/dev/null || true"
  echo "sha256sum ${FILES[*]}"
} > "$P"
LOCAL=$(sha256sum "${FILES[@]}" | sed 's# [*]#  #' | sort)
WP=$(to_wsl_path "$P")
REMOTE=$(wsl.exe -e bash -c "ssh orcdw bash -s < '$WP'" | tr -d '\r' | sort)
if [ "$LOCAL" == "$REMOTE" ]; then
  echo "DEPLOY OK: $(echo "$LOCAL" | wc -l) files, sha256 equal both sides"
else
  echo "DEPLOY SHA MISMATCH"; echo "--- local"; echo "$LOCAL"; echo "--- remote"; echo "$REMOTE"; exit 1
fi
__EOF_E9AO__
mv -f code/partA/deploy_e9aO.sh.deploytmp code/partA/deploy_e9aO.sh
mkdir -p code/partA; cat > code/partA/PROVENANCE_O.txt.deploytmp <<'__EOF_E9AO__'
E9 Part A scheme-O job provenance (2026-10-06; UNCOMMITTED).  LOCAL_GIT_HEAD 8e1cbba97d588e8ec5a6155ffd5a1108a662b62b
Scheme O = e8_paths.cfg(CTL, tau_P=1e-6) via e8_scheme.Step6 (E8 fair-control configuration). Slope = FD (c = 1e-7).
Deployed payload (laptop sha256, LF only; this file excluded):
0a0c6a16fb8cfa6e5d3dd1d963613485bb2035fc764165e9254d3de075fd74db e9aO_gpu.py
3afb7f5df709cd39ec49ed08da5175a750bac805364b85922bfe27f322b89ac1 e9aO_tables.py
eb875fb0b08aadacf23eb9f371cb17da4f3a4c56ba9ff217fb77795d73d159ab e9aO_chain.slurm
6713be3bee6af10ad9bce96554bfc73bdf31c8608dacafb897818927c28642b7 deploy_e9aO.sh
Imported from the Part A payload (deployed earlier, unchanged; see PROVENANCE.txt):
4781f6dda05cce37e0da762c1722e7f1be4042acbfbe88e25e5d2c8e1f22bd01 e9a_gpu.py
Read-only E8 imports (laptop sha256 at deploy time; e8_paths.py / e8_worker.py carry another agent's additive edits since Part A's deploy):
12055aac1f0c1ab643dd7360765a1641bd5278a88f0468ce91a78fee508e242f e6_core.py
a9f20ad93ca3050c276af2c66fbc7df62546a661a91322c18e1ba0c9391cbfc9 e6_m7.py
386346e5b4d75b04d7e137549cbf0ccb5b933ac29c834c0aeea8c123b572950d e6_state.py
da5c2d393389a9f38f6076c5119a022a923068b8aa06e53ef2e354925fcc87c6 e6_weights.py
8ac15a9ed4e80d2798bc33179fdb23b53890d1102d232bb57336e7b7b7ecfc2e e8_compare.py
a784a1cb7f92f8ad250fd7e681ed79f46988b2748cfd080778c4e8769932fe76 e8_driver.py
5e4517fb92055df6cca07269e3a04c7973fd592760882f3bc41efa2abc760da2 e8_formulas.py
23913cdb043ed8264db20ac71d0fc351f76c33ce815b555375b6b1110c16cdae e8_gate.py
02ce026a41c41edce62dbc38c4913865f2981603f390aed436ba0aaf5ff7dd58 e8_localcheck.py
5e6e4110fa3c0d96fde27e3700ce1aea4255c7c06eed2e3b7b09b175fd04e50a e8_paths.py
1e4e55a3c3c829dbaaaabcbf5faf826a8a9775469380444e97329fc9a25d38fe e8_report.py
b6956562a9290e8c68579297f98f9eb7cbdd1d420eb02d1502e13d564d807329 e8_scheme.py
96b83e2bc411fc82c7c15d51caf7b32231f596fd1685fcc251117a0aba1b25b6 e8_step.py
f5d7a35c5bf7520f8740271c1970496612f3fdf01f542010bb6ffff7a0e4b3fa e8_weights.py
ed5fddc5c077ee64ba91e8ab0a3a63b43c3ccdf23a82a1d8717f2a88ff07c477 e8_worker.py
631524c3a7179194a2cfe7242e4c47baab632e0d1d08d300cd95ef81d0d32734 e6_weights.json
90f79a75c97a45e982d2e022afc98ff686b7426c084fed05d081db2f61be78dc e7b_joint_weights.json
Read-only E6b scalar model (tables only):
da34c61099067c8013940caef988d9291794669842157a63166aae24124b335f e6b_cpu.py
__EOF_E9AO__
mv -f code/partA/PROVENANCE_O.txt.deploytmp code/partA/PROVENANCE_O.txt
chmod +x code/partA/*.sh code/partA/*.slurm 2>/dev/null || true
sha256sum code/partA/e9aO_gpu.py code/partA/e9aO_tables.py code/partA/e9aO_chain.slurm code/partA/deploy_e9aO.sh code/partA/PROVENANCE_O.txt
