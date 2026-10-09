set -e; mkdir -p /orcd/pool/005/sanaamz/E9/partA_floor/entries; mkdir -p ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/code/partA ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/logs/partA_floor/slurm; [ -e ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results/partA_floor ] || ln -s /orcd/pool/005/sanaamz/E9/partA_floor ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results/partA_floor; [ -L ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/results/partA_floor ] || { echo results-not-a-symlink >&2; exit 4; }; cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L
mkdir -p code/partA; cat > code/partA/e9aF_gpu.py.deploytmp <<'__EOF_E9AF__'
"""E9 Part A, FLOORED-MOMENTUM norm arm on the seeded plane waves (user approval 2026-10-06; separate job,
results/partA_floor).  Imports jax -> Slurm GPU jobs only, NEVER the login node (--remaining/--groups/--ready: no jax).

Norm change (this arm only, in memory; no file is edited): the step norm e8_scheme.Norm (spec-2.9 norm, s_i = max|u_n,i|)
is replaced, inside this process only, by FlooredNorm (subclass below) with
    s_m = max(max|m_field|, rho_bar * c_bar)   for the three momentum fields (rho_bar, c_bar = the wave state's
                                               background density and sound speed, from Part A's build entry)
and every other field's scale unchanged.  The replacement is bound to the two module globals the schemes read:
    e8_step.Norm   (Step8.__init__: self.norm = Norm(self.un), e8_step.py:162 -> stop test, FGMRES scaling w, logs)
    e8_scheme.Norm (Step6.run: nrm = Norm(un), e8_scheme.py:318 -> same for the earlier scheme; also e8_worker.run_march's
                    reference-norm column S6.Norm(uref_new), e8_worker.py:289)
Schemes: N = e8_paths.NEW (E8 production, Step8), O = e8_paths.cfg(CTL, tau_P=1e-6) (Step6, E8 fair control).
Slope = FD (c = 1e-7) in both.  Waves and M = y / y1_arnoldi from Part A (read-only).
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
import e9a_gpu as A  # noqa: E402

RES_F = os.path.join(A.E9, "results", "partA_floor")
ENT_F = os.path.join(RES_F, "entries")
LOGS_F = os.path.join(A.E9, "logs", "partA_floor")
Y_N = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
Y_O = (0.5, 1.0, 1.5, 2.0, 2.5)
STEPS_F = 20


def plan():
    out = []
    for n in A.NS:
        ents = []
        for y in Y_N:
            ents.append("F|N|n%d|y%s" % (n, A.ytag(y)))
            if y in Y_O:
                ents.append("F|O|n%d|y%s" % (n, A.ytag(y)))
        out.append(("F_n%d" % n, ents))
    return out


def epath(eid):
    return os.path.join(ENT_F, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def remaining():
    return sum(0 if done(e) else 1 for _, ents in plan() for e in ents)


def build_ok(n):
    return A.done("A1|build|n%d" % n) and A.load("A1|build|n%d" % n).get("status") == "ok"


def ready():
    return [g for g, ents in plan() if build_ok(int(g[3:])) and not all(done(e) for e in ents)]


def log(msg):
    os.makedirs(LOGS_F, exist_ok=True)
    with open(os.path.join(LOGS_F, "progress.log"), "a") as fh:
        fh.write("%s %s\n" % (A._now(), msg))
    print(msg, flush=True)


def write(eid, row):
    os.makedirs(ENT_F, exist_ok=True)
    rec = {"entry_id": eid, "row": A.WK._py(row), "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": A._now(),
           "norm": "FLOORED momentum: s_m = max(max|m|, rho_bar c_bar) (e9aF_gpu.FlooredNorm bound to e8_step.Norm and "
                   "e8_scheme.Norm in memory)", "slope": "FD (c = 1e-7)"}
    p = epath(eid)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


def install_floor(floor):
    """Bind FlooredNorm (s_m = max(max|m|, floor)) to e8_step.Norm and e8_scheme.Norm in this process."""
    np, jnp, S6, S8 = A.np, A.jnp, A.S6, A.S8
    Base = S6.Norm if not getattr(S6.Norm, "_e9_floored", False) else S6.Norm._e9_base

    class FlooredNorm(Base):
        _e9_floored = True
        _e9_base = Base
        FLOOR = float(floor)

        def __init__(self, un):
            super().__init__(un)
            s = np.asarray(self.scales, dtype=np.float64)              # production scales (0 -> 1 already applied)
            raw = np.asarray(jnp.max(jnp.abs(un.reshape(5, -1)), axis=1), dtype=np.float64)
            self.raw_scales = [float(x) for x in raw]
            s[1:4] = np.maximum(raw[1:4], self.FLOOR)                  # max(max|m_field|, rho_bar c_bar)
            s = np.where(s == 0.0, 1.0, s)
            self.scales = [float(x) for x in s]
            ncell = int(np.prod(un.shape[1:]))
            w = 1.0 / (s * np.sqrt(5.0 * ncell))
            self.w = jnp.asarray(w).reshape((5,) + (1,) * (un.ndim - 1))

    S6.Norm = FlooredNorm
    S8.Norm = FlooredNorm
    return FlooredNorm


def run_F(cx, scheme, n, y):
    P = A.P
    b = A.load("A1|build|n%d" % n)
    y1, y1l, cfl = b["y1_arnoldi"], b["y1_lin"], b["CFL_ac_RK3"]
    M = y / y1
    c = P.cfg(P.NEW) if scheme == "N" else P.cfg(P.CTL, tau_P=1e-6)
    eid = "F|%s|n%d|y%s" % (scheme, n, A.ytag(y))
    e = {"entry_id": eid, "kind": "MARCH", "h_mult": M, "cfg": c, "nsteps": STEPS_F, "wave": True,
         "section": "E9 A-floor", "label": "floored norm, scheme %s, sound wave n=%d y=%g" % (scheme, n, y)}
    row, extra = A.WK.run_march(cx, e)
    per = A.summarise_march(row, b["p0"])
    for p_, s in zip(per, row.get("steps") or []):
        p_["stalled"] = s.get("stalled")
    probe = A.S8.Norm(cx.S.u)                               # the scales the step actually used (state at t0)
    row.update({"scheme": scheme, "n": n, "y_target": y, "y1_arnoldi": y1, "y1_lin": y1l, "M": M, "y_lin": M * y1l,
                "CFL_ac": M * cfl, "CFL_ac_RK3": cfl, "per_step": per, "extra": extra, "cfg_used": c,
                "norm_floor": probe.FLOOR, "norm_scales_t0": probe.scales, "norm_raw_scales_t0": probe.raw_scales})
    return row


def run_group(g):
    ents = dict(plan())[g]
    n = int(g[3:])
    if all(done(e) for e in ents) or not build_ok(n):
        return
    guard = float(os.environ.get("E9AF_GUARD_S", "19800"))
    tj = float(os.environ.get("E9AF_JOB_T0", time.time()))
    A._jax_imports()
    P = A.P
    for k, v in (("RESULTS_DIR", RES_F), ("ENTRIES_DIR", os.path.join(RES_F, "e8_redirect_entries")),
                 ("HIST_DIR", os.path.join(RES_F, "histories")), ("STEPS_DIR", os.path.join(RES_F, "steps")),
                 ("ATTEMPTS_DIR", os.path.join(RES_F, "attempts")), ("CLAIMS_DIR", os.path.join(RES_F, "claims")),
                 ("LOGS_DIR", LOGS_F), ("PROGRESS_LOG", os.path.join(LOGS_F, "e8_redirect.log")),
                 ("STOP_FILE", os.path.join(RES_F, "STOP"))):
        setattr(P, k, v)
    A.E.assert_l40s()
    b = A.load("A1|build|n%d" % n)
    floor = b["rho0"] * b["c0"]
    try:
        cx = A.make_ctx("WAVEn%d" % n, A.GRID)
        FN = install_floor(floor)
        assert A.S8.Norm is FN and A.S6.Norm is FN
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        for e in ents:
            if not done(e):
                write(e, {"status": "error:context:%s" % type(ex).__name__, "error": A.E.short_error(ex),
                          "traceback": tb[-3000:]})
        return
    log("floor rho_bar c_bar = %.6g installed for n=%d" % (floor, n))
    for e in ents:
        if done(e):
            continue
        if time.time() - tj > guard:
            log("guard reached before %s: leaving it to the successor job" % e)
            return
        log("start %s" % e)
        p = e.split("|")
        row = A.guarded(run_F, cx, p[1], n, float(p[3][1:].replace("p", ".")))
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
__EOF_E9AF__
mv -f code/partA/e9aF_gpu.py.deploytmp code/partA/e9aF_gpu.py
mkdir -p code/partA; cat > code/partA/e9aF_tables.py.deploytmp <<'__EOF_E9AF__'
"""Combined table per n: new scheme (N) and earlier scheme (O) under the production norm (Part A / partA_O entries) and
the floored-momentum norm (partA_floor entries), next to the user's predictions.  Pure python (no jax).
    python e9aF_tables.py [partA_entries] [partA_O_entries] [partA_floor_entries] [out.md]
Amplitude ratio a_{n+1}/a_n: mean over steps 3-20 [min, max]; c = capped steps (of 20; ratios of capped steps included);
inner = max / mean inner iterations per pass over the march; d = steps done if < 20.  Slope = FD (c = 1e-7) everywhere.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from e9a_gpu import NS, ytag  # noqa: E402

R = os.path.join(E9, "results")
ENT_A = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "partA", "entries")
ENT_O = sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, "partA_O", "entries")
ENT_F = sys.argv[3] if len(sys.argv) > 3 else os.path.join(R, "partA_floor", "entries")
OUT = sys.argv[4] if len(sys.argv) > 4 else os.path.join(R, "partA_floor", "tables_floor.md")
YS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
PRED4 = {"O": {0.5: 0.955, 1.0: 0.918, 1.5: 1.054, 2.0: 1.47, 2.5: 2.10},
         "N": {0.5: 0.956, 1.0: 0.914, 1.5: 0.879, 2.0: 0.847, 2.5: 0.812}}


def ld(d, eid):
    p = os.path.join(d, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def cell(row):
    if row is None:
        return "-"
    per = row.get("per_step")
    if per is None:
        return str(row.get("status"))
    use = [p["amp_ratio"] for p in per if p["step"] >= 3 and p["amp_ratio"] is not None]
    its = [i for p in per for i in p["inner_its_per_pass"]]
    nc = sum(1 for p in per if p["capped"])
    s = ("%.4f [%.4f, %.4f]" % (sum(use) / len(use), min(use), max(use))) if use else "no ratio"
    s += "; c %d" % nc
    s += "; inner %s/%s" % ((max(its), "%.0f" % (sum(its) / len(its))) if its else ("-", "-"))
    if len(per) < 20:
        s += "; d %d (%s)" % (len(per), row.get("status"))
    return s


L = ["# New (N) and earlier (O) scheme, production vs floored-momentum norm, seeded plane waves "
     "(measured; slope = FD (c = 1e-7))", "", __doc__.split("\n", 2)[2].strip(), ""]
for n in NS:
    L.append("## n = %d cells per wavelength\n" % n)
    hdr = ["y", "N, production norm", "N, floored norm", "O, production norm", "O, floored norm"]
    if n == 4:
        hdr += ["N predicted", "O predicted"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "---|" * len(hdr))
    for y in YS:
        t = ytag(y)
        cells = ["%g" % y, cell(ld(ENT_A, "A1|n%d|y%s" % (n, t))), cell(ld(ENT_F, "F|N|n%d|y%s" % (n, t))),
                 cell(ld(ENT_O, "O|n%d|y%s" % (n, t))), cell(ld(ENT_F, "F|O|n%d|y%s" % (n, t)))]
        if n == 4:
            cells += ["%.3f" % PRED4["N"][y] if y in PRED4["N"] else "-",
                      "%.3f" % PRED4["O"][y] if y in PRED4["O"] else "-"]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    for sch in ("N", "O"):
        for y in YS:
            r = ld(ENT_F, "F|%s|n%d|y%s" % (sch, n, ytag(y)))
            if r and r.get("per_step"):
                L.append("- floored %s, y = %g, inner its per pass per step: %s" % (sch, y, " ; ".join(
                    "/".join(str(i) for i in p["inner_its_per_pass"]) + ("C" if p["capped"] else "")
                    for p in r["per_step"])))
    L.append("")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT + ".tmp", "w", newline="\n") as fh:
    fh.write("\n".join(L) + "\n")
os.replace(OUT + ".tmp", OUT)
print("wrote %s" % OUT)
__EOF_E9AF__
mv -f code/partA/e9aF_tables.py.deploytmp code/partA/e9aF_tables.py
mkdir -p code/partA; cat > code/partA/e9aF_chain.slurm.deploytmp <<'__EOF_E9AF__'
#!/bin/bash
#SBATCH -J e9aF_chain
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/logs/partA_floor/slurm/%x.%j.log
# E9 Part A, FLOORED-MOMENTUM norm arm, schemes N and O on the seeded waves (copy of e9aO_chain.slurm, names changed).  Submit FROM code/partA:
#   sbatch e9aF_chain.slurm
# Needs Part A's wave states (built by the Part A chain's first group).  If entries remain at start, queues ONE successor
# (afterany; delayed 20 min when no wave state is built yet); generations capped at 15.  Stop: touch
# ../../results/partA_floor/STOP.  Never touches the Part A chain, E8 / E8b / E10 files or jobs, or PAUSE_J10.
set -u
export E9AF_JOB_T0=$(date +%s)
export E9AF_GEN=${E9AF_GEN:-1}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E9=$D/experiments/E9_sound_in_L
cd $E9/code/partA
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e9aF_chain}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  name ${NAME}  generation ${E9AF_GEN}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance: sha256 of the E9 Part A payload and the read-only E8 / E6b imports"
sha256sum *.py *.slurm *.sh PROVENANCE*.txt 2>/dev/null
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
sha256sum $D/experiments/E6b_stabilised_step/code/e6b_cpu.py 2>/dev/null
git -C $D/JAXFLUIDS log -1 --format="JAXFLUIDS %H"
STOP=$E9/results/partA_floor/STOP
N=$($PY e9aF_gpu.py --remaining)
R=$($PY e9aF_gpu.py --ready)
echo "== unfinished entries: $N   ready groups: ${R:-none}"
if [ ! -e "$STOP" ] && [ "${N:-0}" -gt 0 ] && [ "$E9AF_GEN" -lt 15 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    if [ -n "$R" ]; then BEGIN=""; else BEGIN="--begin=now+20minutes"; fi
    j=$(sbatch --parsable -J $NAME $BEGIN --export=ALL,E9AF_GEN=$((E9AF_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e9aF_chain.slurm) \
      && echo "== successor submitted: $j $BEGIN" && echo "$j gen $((E9AF_GEN+1)) $BEGIN $(date)" >> $E9/results/partA_floor/CHAIN_JOBS
  fi
fi
for g in $R; do
  [ -e "$STOP" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E9AF_JOB_T0 ))
  if [ $el -gt ${E9AF_GUARD_S:-19800} ]; then echo "== guard reached before group $g"; break; fi
  echo "== group $g  $(date)"
  $PY e9aF_gpu.py --group $g
  echo "== group $g exit $?  $(date)"
done
$PY e9aF_tables.py || true
N=$($PY e9aF_gpu.py --remaining)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled queued successor $j"; done
  date > $E9/results/partA_floor/ALL_DONE
fi
exit 0
__EOF_E9AF__
mv -f code/partA/e9aF_chain.slurm.deploytmp code/partA/e9aF_chain.slurm
mkdir -p code/partA; cat > code/partA/deploy_e9aF.sh.deploytmp <<'__EOF_E9AF__'
#!/bin/bash
# Deploy E9 Part A floored-norm files (copy of deploy_e9aF.sh, names changed to partA_floor) laptop ->
# ORCD by sha256-checked transfer (LF only).  Usage:  bash deploy_e9aF.sh
# Refuses files with CR bytes or control characters.  Sends heredocs through the WSL socket (orcdw), compares remote
# vs local sha256 of every sent file, exits 1 on mismatch.  Writes each file to a temp name and mv's it into place.
# Never touches anything outside ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L/
# {code/partA (floored-norm files only), logs/partA_floor, results/partA_floor} and the pool folder /orcd/pool/005/sanaamz/E9/partA_floor.
set -e
to_wsl_path() { local p="$1"; command -v cygpath >/dev/null 2>&1 && p=$(cygpath -u "$p"); printf '%s\n' "$p" | sed -E 's#[\]#/#g; s#^([A-Za-z]):/#/\1/#; s#^/([A-Za-z])/#/mnt/\L\1/#'; }
L="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$L/../.." && pwd)"
R='~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E9_sound_in_L'
cd "$E"
FILES=(code/partA/e9aF_gpu.py code/partA/e9aF_tables.py code/partA/e9aF_chain.slurm code/partA/deploy_e9aF.sh code/partA/PROVENANCE_F.txt)
P="$L/.deploy_payload_F.sh"
MARK='__EOF_E9AF__'
{
  echo "set -e; mkdir -p /orcd/pool/005/sanaamz/E9/partA_floor/entries; mkdir -p $R/code/partA $R/results $R/logs/partA_floor/slurm; [ -e $R/results/partA_floor ] || ln -s /orcd/pool/005/sanaamz/E9/partA_floor $R/results/partA_floor; [ -L $R/results/partA_floor ] || { echo results-not-a-symlink >&2; exit 4; }; cd $R"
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
__EOF_E9AF__
mv -f code/partA/deploy_e9aF.sh.deploytmp code/partA/deploy_e9aF.sh
mkdir -p code/partA; cat > code/partA/PROVENANCE_F.txt.deploytmp <<'__EOF_E9AF__'
E9 Part A floored-momentum norm arm provenance (2026-10-06; UNCOMMITTED).  LOCAL_GIT_HEAD 8e1cbba97d588e8ec5a6155ffd5a1108a662b62b
Norm change (this arm only, in memory): e9aF_gpu.FlooredNorm (subclass of e8_scheme.Norm), s_m = max(max|m|, rho_bar c_bar), bound to e8_step.Norm (used at e8_step.py:162) and e8_scheme.Norm (used at e8_scheme.py:318, e8_worker.py:289). No E8 file edited. Slope = FD (c = 1e-7).
Deployed payload (laptop sha256, LF only; this file excluded):
c627ad439e4ce2763386fb7ff99cf7113578315dd9b14b9f93e8f99bec5aa20e e9aF_gpu.py
2fedf87e53ace96dacbc11254c0e8b4ff105395223861d1dc88f2f8c79e80b3f e9aF_tables.py
9a1ada941df6a70ce13c7d2b15709bab2f76cc248c09826b5bb142b00c33669f e9aF_chain.slurm
0b9bd7753e4176becda8802a14263c921f5617d2ddb7cab1ae9e653e45237d3b deploy_e9aF.sh
Imported from the Part A payload (deployed earlier, unchanged):
4781f6dda05cce37e0da762c1722e7f1be4042acbfbe88e25e5d2c8e1f22bd01 e9a_gpu.py
Read-only E8 imports (laptop sha256 at deploy time):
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
__EOF_E9AF__
mv -f code/partA/PROVENANCE_F.txt.deploytmp code/partA/PROVENANCE_F.txt
chmod +x code/partA/*.sh code/partA/*.slurm 2>/dev/null || true
sha256sum code/partA/e9aF_gpu.py code/partA/e9aF_tables.py code/partA/e9aF_chain.slurm code/partA/deploy_e9aF.sh code/partA/PROVENANCE_F.txt
