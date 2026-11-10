#!/bin/bash
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --exclude=node3006,node4207
#SBATCH -J ltj_wdry
#SBATCH -o /orcd/pool/005/sanaamz/S5_3d/lean_two_jobs/dry/ltj_wdry.%j.log
# CPU dry run of the ARK3 / ARK4 warm-started search (9 Nov, Sanaa option A; ../LOG.md D11).  No GPU.  Never touches the
# live run folder except to READ it (cp):  sbatch --export=ALL,S5_CODE_ROOT=<tree> ltj_warm_dry.slurm
#   A. the laptop tests on ORCD's python: test_ltj_warm.py (synthetic curves + the replay of job 28252585's measured
#      TGC_64 probes) and test_ltj.py (job-1 task graph: --search-start warm on ARK3 / ARK4 only)
#   B. a COPY of run_ltj1t's json/ (finished rungs = match JSONs, per-N run JSONs = the cache) and of the job-1 case root
#   C. ltj.py config --job 1 against the copy: the cmp task command lines (ARK3 / ARK4 carry --search-start warm,
#      RK3 / RK4 do not)
#   D. RESUME: every ARK3 / ARK4 command line of C, exactly as the scheduler runs it (cwd = the tree), against the copy
#      with LTJ_SEARCH_DRY=1 (the case wiring stubbed: no E31 context on CPU; the first step count with no run on disk
#      stops the process, rc 78; rc 0 = every rung finished): finished rungs skipped, the next rung's [warm] line names
#      the previous answer, the guess and the runs on disk.  The copy must be byte-identical afterwards (nothing written)
#   E. the real entry point WITHOUT the dry stubs (one ARK3, one ARK4, one RK3 command) to the E31 context
#      (S5_TEST_STOP_AT_CONTEXT=1: exit 77): 'search start: WARM' for ARK3 / ARK4, none for RK3; tree check OK
set -u
D=${S5_CODE_ROOT:?}
LD=$D/experiments/S5_3d/lean_two_jobs
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
PY=$MAIN/env/bin/python
LIVE=${LTJ_WDRY_LIVE:-$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj1t}
POOL=/orcd/pool/005/sanaamz/S5_3d/lean_two_jobs
W=$POOL/dry/wdry_${SLURM_JOB_ID:-x}
mkdir -p "$W"
echo "== warm-search dry run on $(hostname) $(date), tree $D ($(head -1 $D/DEPLOY_COMMIT.txt)), live (read only) $LIVE"
R=()
res() { R+=("$1 rc $2 (want $3) $(case " $3 " in *" $2 "*) echo OK;; *) echo FAIL;; esac)"); echo "== RESULT $1 rc $2 want $3"; }
# ---- A
cd "$LD/code"
$PY -B test_ltj_warm.py > "$W/A1.log" 2>&1; res "A1 test_ltj_warm (synthetic + replay)" $? 0
sed -n '/^REPLAY/,$p' "$W/A1.log"
S5_EXPERIMENTS=$MAIN/experiments $PY -B test_ltj.py > "$W/A2.log" 2>&1; res "A2 test_ltj (job-1 graph, flag)" $? 0
tail -1 "$W/A2.log"
# ---- B (read only on the live folder)
mkdir -p "$W/out" "$W/cases"
cp -a "$LIVE/json" "$W/out/"; res "B copy json/" $? 0
cp -a "$POOL/cases/run_ltj1t/." "$W/cases/"; res "B copy the case root" $? 0
( cd "$W/out" && find json -type f | sort | xargs sha256sum ) > "$W/before.sha"
echo "== copy: $(wc -l < $W/before.sha) files; finished rungs (match JSONs) per comparator folder:"
( cd "$W/out/json" && find . -path '*match*' -name '*_N*.json' | sed 's|/[^/]*$||' | sort | uniq -c )
echo "== live rc markers (read only):"; ls "$LIVE/state/rc" 2>/dev/null | tr '\n' ' '; echo
# ---- C
export LTJ_JOB=1 JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_CODE_ROOT=$D S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export FOC_LASTFIELD=$W/lf LTJ_MON=$W/mon LTJ_DUMP=$W/dump LTJ_CASE_ROOT=$W/cases
mkdir -p "$W/work" "$W/lf" "$W/mon" "$W/dump" "$W/prices"
cd "$D"
$PY -B $LD/code/ltj.py config --job 1 --py $PY --out "$W/out" --work "$W/work" \
  --stock-work /orcd/pool/005/sanaamz/S5_3d/halves_fullT_vs_ark3/work --code-root "$D" --price-root "$W/prices" \
  --net-a x --net-sha-a x --net-b x --net-sha-b x --max-procs 8 --budget 0.92 --margin-mib 2048 \
  --write "$W/config.json" > "$W/C.log" 2>&1; res "C ltj.py config --job 1 (copy paths)" $? 0
$PY - "$W/config.json" "$W/cmds" <<'EOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
n = 0
for t in cfg["tasks"]:
    if t["id"].startswith("cmp:"):
        for i, c in enumerate(t["cmds"]):
            warm = "--search-start" in c
            print("== config %s cmd %d: %s" % (t["id"], i, "WARM search" if warm else "cold search (unchanged)"))
            open("%s_%s_%d.json" % (sys.argv[2], t["id"].replace(":", "_"), i), "w").write(json.dumps(c))
            n += 1
print("== %d comparator command lines" % n)
EOF
# ---- D
for f in "$W"/cmds_cmp_*_ark3_*.json "$W"/cmds_cmp_*_ark4_*.json; do
  [ -e "$f" ] || continue
  b=$(basename "$f" .json)
  mapfile -t AV < <($PY -c "import json,sys; [print(x) for x in json.load(open(sys.argv[1]))]" "$f")
  LTJ_SEARCH_DRY=1 "${AV[@]}" > "$W/D_$b.log" 2>&1; g=$?
  echo "---- D $b (rc $g)"
  grep -E "search start|\[warm\]|DRY|REFUSED|STOPPED|Traceback|Error|tree check" "$W/D_$b.log" | cut -c1-400 | tail -12
  res "D resume dry $b: stops at the first new run (78) or all done (0)" $g "78 0"
done
( cd "$W/out" && find json -type f | sort | xargs sha256sum ) > "$W/after.sha"
cmp -s "$W/before.sha" "$W/after.sha"; res "D the copy is byte-identical after the dry runs (nothing written)" $? 0
# ---- E
for pat in ark3 ark4 rk3; do
  f=$(ls "$W"/cmds_cmp_TGC_64_${pat}_0.json 2>/dev/null | head -1)
  [ -n "$f" ] || { res "E $pat command line present" 1 0; continue; }
  mapfile -t AV < <($PY -c "import json,sys; [print(x) for x in json.load(open(sys.argv[1]))]" "$f")
  # 9 Nov (dry run 28502674): the cmp tasks wire their case from the stored case root (ljc), so they never call
  # e31ctx.context and S5_TEST_STOP_AT_CONTEXT never fires: the first NEW step count starts a real CPU run (in the
  # copy).  Bound each command by a wall timeout instead: rc 124 (timed out inside the first new run) or 77 passes.
  S5_TEST_STOP_AT_CONTEXT=1 timeout ${LTJ_WDRY_E_SECONDS:-420} "${AV[@]}" > "$W/E_$pat.log" 2>&1; g=$?
  echo "---- E $pat (rc $g)"; grep -E "search start|\[warm\]|REACHED_CONTEXT|tree check|REFUSED|Traceback" "$W/E_$pat.log" | cut -c1-300
  w=$(grep -c "search start: WARM" "$W/E_$pat.log")
  [ $g = 124 ] && g=77
  if [ $pat = rk3 ]; then [ $w = 0 ] || g=93; else [ $w = 1 ] || g=94; grep -q "\[warm\]" "$W/E_$pat.log" || g=95; fi
  grep -qE "Traceback|REFUSED" "$W/E_$pat.log" && g=96
  res "E $pat real entry point, real case wiring, into its first new run (warm lines only for ARK3 / ARK4, no Traceback; 124 counted as 77)" $g 77
done
( cd "$W/out" && find json -type f | sort | xargs sha256sum ) > "$W/after2.sha"
echo "== E wrote (record only; provenance at the start of a real process): $(diff $W/after.sha $W/after2.sha | grep -c '^>') file(s)"
echo "== SUMMARY $(date)"
for x in "${R[@]}"; do echo "== $x"; done
