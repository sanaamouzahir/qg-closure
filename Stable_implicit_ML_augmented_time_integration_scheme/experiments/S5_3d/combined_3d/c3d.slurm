#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207 # node3006: CUDA init fails (memory orcd-bad-node3006); node4207: job 28061413's GPU
                                    # was full before any component ran (driver OOM, job's own peak 1.4 GB; LOG.md D2)
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00           # the partition's limit; USR1 900 s before it -> requeue (resume)
#SBATCH --time-min=04:00:00         # backfill may start it with a window >= 4 h (LOG D2)
#SBATCH --requeue                   # pre-emption: requeued; every stage resumes from its finished markers
#SBATCH --signal=B:USR1@900
#SBATCH -J c3d_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/combined_3d/run_c3d/log/%x.%j.log
#SBATCH --open-mode=append
# THE COMBINED 3-D JOB (Sanaa 6 Nov: every pending 3-D component in ONE job; combined_3d/PLAN.md).  Each component runs
# its OWN deployed tree and its OWN script, unchanged (its sha gates, pass rules, records, memory fractions, slots):
#   A  full-T comparison, frozen-alpha0 smooth flux        s5_trees/67a570ea   smooth_flux_cmp/sfc.slurm
#   B  full-T comparison, smoothed wave-speed flux         s5_trees/2ad0550d   smooth_flux_cmp/sfc.slurm
#   C  screening of the 3 new low-q cases (gate)           s5_trees/49f80b94   lowq_new_cases/lq.slurm
#   D  validation of the smooth positivity treatment (gate) s5_trees/f3492d8b  smooth_positivity/spv.slurm
#   D-arms  heaters + smooth positivity, both fluxes (iff D PASS)   combined_3d/code/c3_chain.sh + spc.py in the
#   C-arms  each passing new case, both fluxes (iff C PASS)         two arm trees (this one = smooth speed, LFTREE below
#                                                                   = frozen alpha0) + lqc.py
# SCHEDULE (LOG D3, after job 28061413 died of GPU memory oversubscription: C || D and A || B each asked ~1.8 x the
# card).  Components that share the ONE L40S are run in GROUPS: groups one after the other, the members of a group at
# the same time.  C3D_SCHED1 / C3D_SCHED2: groups separated by "/", members of one group joined by "+".
# Default: stage 1 = C / D, stage 2 = A / B / D arms (lf0 / soft) / C arms (lf0 / soft): every component ALONE on the GPU
# (each still runs its own processes in parallel, as it was sized).  Before every group (and every rerun alone):
# drain = no process of an earlier component alive (every component process carries C3D_TAG=<segment>:<name> in its
# environment: leftovers are found by tag, TERM then KILL) and the allocated GPU's used memory <= C3D_GPU_USED_MAX_MIB
# (1024; waited for up to C3D_DRAIN_MAX_S = 600 s, then STOP exit 3 = the D2 GPU-empty gate).
# BUDGET PREFLIGHT (machine check, every segment, dry run too): each component's declared processes x memory fraction
# are parsed from ITS OWN script (lq.slurm / spv.slurm waves; sfc_stages.sh / c3_chain.sh slots x fraction and the
# retime-alone fraction; the prices fraction below); for every group the sum of the members' peaks must be
# <= C3D_BUDGET (0.92) or the job REFUSES to start (exit 4).  The figure with ~C3D_CTX_MIB (512) MiB per CUDA context
# outside the fraction is printed beside it (warning only: the components' own caps are not changed here).
# Stage 0 every segment: DRYRUN=1 of every component script (all sha gates, inputs, plans, import walks; no jax) + the
#   wrapper manifests + the budget preflight; any failure = STOP.  Stage 1: the gate components by C3D_SCHED1; one that
#   ends with rc != 0 is rerun ALONE once (resume).  Then c3_gates.py writes verdicts.json + membership.json (run record)
#   BEFORE stage 2.  Stage 2: the new cases' L40S prices (alone), then the member chains by C3D_SCHED2 under the global
#   slot limit of 4 python processes (sitecustomize shim; retimes run alone).
# EXIT: 0; 5 = c3_gates refused; 6 = restart cap; 9 = every stage-1 component failed; 10 = every stage-2 chain failed; 11 = both (so sacct is not COMPLETED
#   for a dead run); 3 = the allocated GPU is not empty / not readable (D2); 4 = a gate / the budget refused;
#   USR1 = requeue + exit 0 (unchanged).
#   cd <this tree>/experiments/S5_3d/combined_3d && sbatch --export=ALL,S5_CODE_ROOT=<this tree> c3d.slurm
# Dry run (no jax): DRYRUN=1 S5_CODE_ROOT=<this tree> bash c3d.slurm
# Schedule simulation (CPU job, no jax, no GPU; components replaced by stubs that exit C3D_SIM_RC_<name> and leave a
#   tagged orphan behind): C3D_SIM=1 C3D_RUN=<scratch> C3D_POOLR=<scratch> S5_CODE_ROOT=<this tree> bash c3d.slurm
set -u
DRY=${DRYRUN:-}
SIM=${C3D_SIM:-}
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
SELF=${S5_CODE_ROOT:?S5_CODE_ROOT = this tree}
TR=$HOME/s5_trees
SI=Stable_implicit_ML_augmented_time_integration_scheme
LFTREE_COMMIT=111328d2b48cad04b6a319a8a7b51cce56b9e5f7
TA=$TR/67a570ea/$SI; TB=$TR/2ad0550d/$SI; TC=$TR/49f80b94/$SI; TD=$TR/f3492d8b/$SI
TXS=$SELF; TXL=$TR/${LFTREE_COMMIT:0:8}/$SI
RUN0=$MAIN/experiments/S5_3d/combined_3d/run_c3d
POOLR0=/orcd/pool/005/sanaamz/S5_3d/combined_3d/run_c3d
RUN=${C3D_RUN:-$RUN0}
POOLR=${C3D_POOLR:-$POOLR0}
if [ -n "$SIM" ]; then
  rp() { realpath -m "$1"; }
  [ -n "${C3D_RUN:-}" ] && [ -n "${C3D_POOLR:-}" ] \
    && case "$(rp "$RUN")/" in "$(rp "$RUN0")/"*) false;; *) true;; esac \
    && case "$(rp "$POOLR")/" in "$(rp "$POOLR0")/"*) false;; *) true;; esac \
    || { echo "== STOP: C3D_SIM needs its own C3D_RUN and C3D_POOLR (never the real run folders)"; exit 4; }
fi
ST=$RUN/state
PY=$MAIN/env/bin/python
G10OUT=$MAIN/experiments/S5_3d/g10_fullrun/run_g10
PREVOUT=$MAIN/experiments/S5_3d/halves_fd_relstop/run_hfr
OLDF=$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_fullT3d
PRICE_OLD=$OLDF/prices/cost_breakeven_3d_like_1d
SEG=${SLURM_JOB_ID:-dry}_${SLURM_RESTART_COUNT:-0}
LOG=$RUN/log
SCHED1=${C3D_SCHED1:-C / D}
SCHED2=${C3D_SCHED2:-A_sfc_lf0 / B_sfc_soft / D_spc_lf0 / D_spc_soft / C_lqc_lf0 / C_lqc_soft}
SFC_SLOTS_C3D=4                     # the SFC_SLOTS the chains A / B are given (their own default, passed explicitly)
PRICES_FRAC=0.9                     # lqc.py prices: one process, alone
mkdir -p "$LOG" "$ST"
echo "== combined 3-D job  self $SELF ($(head -1 $SELF/DEPLOY_COMMIT.txt 2>/dev/null))  lf arm tree $TXL  run $RUN"
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID:-none}  restarts ${SLURM_RESTART_COUNT:-0}${DRY:+  DRY RUN}${SIM:+  SCHEDULE SIMULATION}"
echo "== schedule: stage 1 [$SCHED1]  stage 2 [$SCHED2]"
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
if [ -z "$DRY" ] && [ "${SLURM_RESTART_COUNT:-0}" -gt "${C3D_MAX_RESTARTS:-60}" ]; then
  echo "restart cap reached $(date)" > "$RUN/STOPPED_RESTART_CAP.txt"; echo "== STOP: restart cap"; exit 6; fi
on_usr1() { echo "== USR1 $(date): time limit near: requeue (every stage resumes)"; echo "$(date) $SEG" >> "$ST/usr1.txt"
            scontrol requeue "$SLURM_JOB_ID"; exit 0; }
trap on_usr1 USR1
bgwait() { "$@" & local p=$!; wait $p; return $?; }      # a background child + wait: the USR1 trap can fire
# ------------------------------------------------------------------------------------------------ stage 0: identity gates
for t in "$TA" "$TB" "$TC" "$TD" "$TXS" "$TXL"; do
  [ -f "$t/DEPLOY_COMMIT.txt" ] || { echo "== STOP: tree $t is not deployed"; exit 4; }
  echo "== tree $t: $(head -1 $t/DEPLOY_COMMIT.txt)"
done
for x in "TA:67a570ea" "TB:2ad0550d" "TC:49f80b94" "TD:f3492d8b" "TXL:${LFTREE_COMMIT:0:8}"; do
  v=${x%%:*}; want=${x##*:}; t=${!v}
  grep -q "commit $want" "$t/DEPLOY_COMMIT.txt" || { echo "== STOP: $t carries $(head -1 $t/DEPLOY_COMMIT.txt), not $want"; exit 4; }
done
for t in "$TXS" "$TXL"; do
  ( cd "$t/experiments/S5_3d/combined_3d/code" && sha256sum -c --quiet C3D_MANIFEST.sha256 ) || { echo "== STOP: combined_3d manifest fails in $t"; exit 4; }
done
cmp -s "$TXS/experiments/S5_3d/combined_3d/code/C3D_MANIFEST.sha256" "$TXL/experiments/S5_3d/combined_3d/code/C3D_MANIFEST.sha256" \
  || { echo "== STOP: the two arm trees carry different wrapper manifests"; exit 4; }
echo "== wrapper manifests ok (both arm trees, byte-equal)"
SC=$( cd /tmp && env -u PYTHONPATH $PY -c "import importlib.util as u; s = u.find_spec('sitecustomize'); print(s.origin if s else 'none')" )
[ "$SC" = none ] || { echo "== STOP: the venv already has a sitecustomize ($SC): the slot shim would shadow it"; exit 4; }
# ------------------------------------------------------------------------------------------------ stage 0: memory budget
# budget <sched1> <sched2>: exit 0 = every group within C3D_BUDGET; 4 = refused (over budget, unknown or missing member,
# a declaration that cannot be parsed: fail closed).  Reads the components' scripts; changes nothing.
budget() {
  C3B_SCHED1="$1" C3B_SCHED2="$2" C3B_LQ="$TC/experiments/S5_3d/lowq_new_cases/lq.slurm" \
  C3B_SPV="$TD/experiments/S5_3d/smooth_positivity/spv.slurm" \
  C3B_SFC_A="$TA/experiments/S5_3d/smooth_flux_cmp/code/sfc_stages.sh" C3B_SFC_B="$TB/experiments/S5_3d/smooth_flux_cmp/code/sfc_stages.sh" \
  C3B_CH_XL="$TXL/experiments/S5_3d/combined_3d/code/c3_chain.sh" C3B_CH_XS="$TXS/experiments/S5_3d/combined_3d/code/c3_chain.sh" \
  C3B_SFC_SLOTS=$SFC_SLOTS_C3D C3B_PRICES=$PRICES_FRAC C3B_BUDGET=${C3D_BUDGET:-0.92} \
  C3B_CARD_MIB=${C3D_CARD_MIB:-46068} C3B_CTX_MIB=${C3D_CTX_MIB:-512} \
  $PY -B - <<'PYEOF'
import os, re, sys
E = os.environ
def stop(msg):
    print("== STOP (budget): " + msg); sys.exit(4)
def waves(path):
    """[(n_processes, sum_fraction)] per wave of a launch-everything-then-wait script (lq.slurm, spv.slurm)."""
    lines = open(path).read().splitlines()
    k = [i for i, l in enumerate(lines) if re.match(r"\s*export XLA_PYTHON_CLIENT_PREALLOCATE=false", l)]
    if not k: stop("%s: no 'export XLA_PYTHON_CLIENT_PREALLOCATE=false' anchor" % path)
    cur, stack, out, w = None, [], [], [0, 0.0]
    for l in lines[k[-1]:]:
        l = l.split(" #")[0] if not l.lstrip().startswith("#") else ""
        if not l.strip(): continue
        m = re.match(r"\s*export XLA_PYTHON_CLIENT_MEM_FRACTION=([0-9.]+)\s*$", l)
        if m: cur = float(m.group(1)); continue
        if re.match(r"\s*[A-Za-z_]\w*\(\)\s*\{", l): continue          # a function definition, not a launch
        if re.search(r"\b(while|until)\b", l) or (re.search(r"\bfor\b", l) and not re.search(r"\bfor\s+\w+\s+in\s+[^;]*;\s*do\b", l)):
            stop("%s: a loop form the budget parser does not handle: %s" % (path, l.strip()))
        for f in re.findall(r"\bfor\s+\w+\s+in\s+([^;]*);\s*do\b", l):
            if "$" in f and f.strip() != '"${PIDS[@]}"':
                stop("%s: a for-list that is not literal: %s" % (path, l.strip()))
            stack.append(len(f.split()))
        if re.search(r"[^&>]&[^&>]", l) and not re.search(r"(?<!&)&\s*$", l) and not re.search(r"\blaunch\b", l):
            stop("%s: a mid-line background '&' the budget parser does not handle: %s" % (path, l.strip()))
        bg = re.search(r"(?<!&)&\s*$", l) or re.search(r"(^|;|\bdo)\s*(\w+=\S+\s+)*launch\s", l)
        if bg:
            mf = re.search(r"XLA_PYTHON_CLIENT_MEM_FRACTION=([0-9.]+)\s+(\w+=\S+\s+)*launch\b", l)
            fr = float(mf.group(1)) if mf else cur
            if fr is None: stop("%s: a launch with no memory fraction: %s" % (path, l.strip()))
            n = 1
            for s in stack: n *= s
            w[0] += n; w[1] += n * fr
        if re.search(r"\bwait(all)?\b", l) and w[0]:
            out.append(tuple(w)); w = [0, 0.0]
        for _ in re.findall(r"\bdone\b", l):
            if not stack: stop("%s: 'done' with no open loop: %s" % (path, l.strip()))
            stack.pop()
    if w[0]: out.append(tuple(w))
    if not out: stop("%s: no launch found" % path)
    return out
def pool(path, slots_var, frac_var, slots_given=None):
    """[(slots, slots x fraction), (1, retime-alone fraction)] of a pool script (sfc_stages.sh, c3_chain.sh)."""
    t = open(path).read()
    ms = re.search(r"SLOTS=\$\{%s:-([0-9]+)\}" % slots_var, t)
    mf = re.search(r"XLA_PYTHON_CLIENT_MEM_FRACTION=\$\{%s:-([0-9.]+)\}" % frac_var, t)
    mr = re.findall(r"^\s*export XLA_PYTHON_CLIENT_MEM_FRACTION=([0-9.]+)\s*$", t, re.M)
    if not (ms and mf): stop("%s: slots / fraction declaration not found" % path)
    n = int(slots_given if slots_given is not None else E.get(slots_var) or ms.group(1))
    f = float(E.get(frac_var) or mf.group(1))
    return [(n, n * f)] + [(1, float(x)) for x in mr]
comp = {
    "C": ("lq.slurm 9 x 0.1", lambda: waves(E["C3B_LQ"])),
    "D": ("spv.slurm waves", lambda: waves(E["C3B_SPV"])),
    "A_sfc_lf0": ("sfc_stages.sh (tree A)", lambda: pool(E["C3B_SFC_A"], "SFC_SLOTS", "SFC_MEMFRAC", E["C3B_SFC_SLOTS"])),
    "B_sfc_soft": ("sfc_stages.sh (tree B)", lambda: pool(E["C3B_SFC_B"], "SFC_SLOTS", "SFC_MEMFRAC", E["C3B_SFC_SLOTS"])),
    "D_spc_lf0": ("c3_chain.sh (lf arm tree)", lambda: pool(E["C3B_CH_XL"], "C3_CHAIN_SLOTS", "C3_MEMFRAC")),
    "D_spc_soft": ("c3_chain.sh (this tree)", lambda: pool(E["C3B_CH_XS"], "C3_CHAIN_SLOTS", "C3_MEMFRAC")),
    "C_lqc_lf0": ("c3_chain.sh (lf arm tree)", lambda: pool(E["C3B_CH_XL"], "C3_CHAIN_SLOTS", "C3_MEMFRAC")),
    "C_lqc_soft": ("c3_chain.sh (this tree)", lambda: pool(E["C3B_CH_XS"], "C3_CHAIN_SLOTS", "C3_MEMFRAC")),
    "prices": ("lqc.py prices, alone", lambda: [(1, float(E["C3B_PRICES"]))]),
}
need = {"1": {"C", "D"}, "2": {"A_sfc_lf0", "B_sfc_soft", "D_spc_lf0", "D_spc_soft", "C_lqc_lf0", "C_lqc_soft"}}
B, card, ctx = float(E["C3B_BUDGET"]), float(E["C3B_CARD_MIB"]), float(E["C3B_CTX_MIB"])
groups = []
for st in ("1", "2"):
    gs = [[m.strip() for m in g.split("+") if m.strip()] for g in E["C3B_SCHED" + st].split("/") if g.strip()]
    seen = [m for g in gs for m in g]
    bad = [m for m in seen if m not in need[st]]
    if bad: stop("stage %s: unknown member(s) %s" % (st, bad))
    if sorted(seen) != sorted(need[st]): stop("stage %s: every member exactly once: have %s, need %s" % (st, sorted(seen), sorted(need[st])))
    if st == "2": groups.append(("2", ["prices"]))
    groups += [(st, g) for g in gs]
worst, refuse = 0.0, False
for st, g in groups:
    peaks = []
    for m in g:
        what, f = comp[m]
        ws = f()
        n, s = max(ws, key=lambda x: x[1])
        sc = max(x[1] + x[0] * ctx / card for x in ws)          # the worst phase with its contexts counted
        peaks.append((m, n, s, what, ws, sc))
    S = sum(p[2] for p in peaks); Sc = sum(p[5] for p in peaks)
    ok = S <= B + 1e-9
    worst = max(worst, S); refuse |= not ok
    print("== budget stage %s group [%s]: fractions %.3f (with %d MiB per CUDA context: %.3f)  limit %.2f  %s" % (
        st, " + ".join(g), S, ctx, Sc, B, "ok" if ok else "OVER: REFUSED"))
    for m, n, s, what, ws, sc in peaks:
        print("     %-11s peak %d proc  %.3f   (%s; waves/phases %s)" % (m, n, s, what, ", ".join("%dx->%.3f" % w for w in ws)))
    if ok and Sc > B + 1e-9:
        print("     warning: with the per-context overhead the group reaches %.3f of the card (the components' own caps)" % Sc)
if refuse: stop("a concurrently scheduled set asks more than %.2f of the card" % B)
print("== budget ok: worst group %.3f <= %.2f" % (worst, B))
PYEOF
}
pre() {   # pre <name> <tree> <script> [env ...]: the component's own dry run (its every gate; no jax)
  local nm=$1 t=$2 s=$3; shift 3
  ( cd "$(dirname "$t/$s")" && env DRYRUN=1 S5_CODE_ROOT="$t" "$@" bash "$t/$s" ) > "$LOG/preflight_${nm}_$SEG.log" 2>&1
  local r=$?; echo "== preflight $nm ($t/$s): rc $r  (log preflight_${nm}_$SEG.log)"; return $r
}
P0=0
pre A "$TA" experiments/S5_3d/smooth_flux_cmp/sfc.slurm || P0=1
pre B "$TB" experiments/S5_3d/smooth_flux_cmp/sfc.slurm || P0=1
pre C "$TC" experiments/S5_3d/lowq_new_cases/lq.slurm || P0=1
pre D "$TD" experiments/S5_3d/smooth_positivity/spv.slurm || P0=1
pre XS "$TXS" experiments/S5_3d/smooth_flux_cmp/sfc.slurm || P0=1
pre XL "$TXL" experiments/S5_3d/smooth_flux_cmp/sfc.slurm || P0=1
[ $P0 = 0 ] || { echo "== STOP: a component's identity / sha gates failed (preflight logs)"; exit 4; }
echo "== stage 0: every component tree proven (its own gates)"
budget "$SCHED1" "$SCHED2" || { echo "== STOP: the GPU memory budget refused the schedule"; exit 4; }
if [ -n "$DRY" ]; then
  ( cd "$TXS" && S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments $PY -B experiments/S5_3d/combined_3d/code/test_c3d.py > "$LOG/dry_test_c3d.log" 2>&1 ) && echo "== test_c3d.py passes here" || { echo "== STOP: test_c3d.py"; exit 4; }
  echo "== DRY RUN: stage 1 = [$SCHED1] (C: $TC lq.slurm -> $RUN/stage1_lq; D: $TD spv.slurm -> $RUN/stage1_spv); stage 2 = prices, then [$SCHED2] (D / C arms by membership)"
  exit 0
fi
if [ -z "$SIM" ]; then
  $PY -c "import jax; d = jax.devices()[0]; assert d.platform == 'gpu' and 'L40S' in d.device_kind, d; print('== GPU:', d.device_kind)" || { echo "== STOP: no L40S visible to JAX"; exit 3; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi
# ------------------------------------------------------------------------------------------------ drain + stubs
# GPU-empty gate (D2, 6 Nov: job 28061413 on node4207 got a GPU that was already full -- driver-level out-of-memory at
# context creation / CUBIN load while the job's own processes peaked at 1.4 GB -- and every component died in seconds).
# Called by drain (after this job's leftovers are killed), so any memory in use is not ours: STOP (exit 3), launch nothing.
GPU_MAX=${C3D_GPU_USED_MAX_MIB:-1024}
case $GPU_MAX in ''|*[!0-9]*) echo "== STOP: C3D_GPU_USED_MAX_MIB=$GPU_MAX is not an integer"; exit 4;; esac
gpu_used() {    # gpu_used [q]: GPU_USED = MiB used on the allocated GPU, GPU_APPS = compute apps; 1 = unreadable / ambiguous
  local rows n cvd
  GPU_USED=; rows=$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  GPU_APPS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';')
  n=$(printf '%s\n' "$rows" | grep -c .)
  [ -n "${1:-}" ] || echo "== GPUs listed (index,uuid,MiB used): $(printf '%s' "$rows" | tr '\n' ';')  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
  if [ "$n" = 1 ]; then GPU_USED=${rows##*,}
  else   # nvidia-smi ignores CUDA_VISIBLE_DEVICES: pick the allocated GPU by index or UUID, else refuse to guess
    cvd=${CUDA_VISIBLE_DEVICES:-}; cvd=${cvd%%,*}
    GPU_USED=$(printf '%s\n' "$rows" | awk -F, -v c="$cvd" 'c != "" && ($1 == c || $2 == c) {print $3; exit}')
  fi
  case $GPU_USED in ''|*[!0-9]*) GPU_USED=; return 1;; esac
}
gpu_clean() {   # gpu_clean <where>: 0 iff the allocated GPU holds <= GPU_MAX MiB
  gpu_used || { echo "== STOP: GPU memory.used unreadable, or several GPUs and none matches CUDA_VISIBLE_DEVICES, before $1"; return 1; }
  echo "== GPU memory used before $1: $GPU_USED MiB (limit $GPU_MAX; compute apps, often blind to other jobs: ${GPU_APPS:-none})"
  if [ "$GPU_USED" -gt "$GPU_MAX" ]; then
    echo "$(date) $(hostname) job ${SLURM_JOB_ID:-none} before $1: GPU used $GPU_USED MiB; apps: ${GPU_APPS:-none}" >> "$ST/gpu_not_empty.txt"
    echo "== STOP: the allocated GPU on $(hostname) holds $GPU_USED MiB before $1 with none of this job's processes alive: exclude the node, resubmit"
    return 1
  fi
}
tagpids() {     # the pids of every process (any depth, re-parented too) of this segment's components
  local f p
  for f in /proc/[0-9]*/environ; do
    p=${f#/proc/}; p=${p%/environ}; [ "$p" = "$$" ] && continue
    { timeout 5 tr '\0' '\n' < "$f"; } 2>/dev/null | grep -q "^C3D_TAG=${SEG}:" && echo "$p"
  done
}
drain() {       # drain <label>: before <label> starts: no earlier component process alive, GPU memory used <= GPU_MAX
  local lab=$1 t=0 ps
  ps=$(tagpids | tr '\n' ' ')
  if [ -n "${ps// /}" ]; then
    echo "== drain before $lab: leftover process(es) of earlier components: $ps: TERM  $(date)"
    kill -TERM $ps 2>/dev/null; sleep 15
    ps=$(tagpids | tr '\n' ' '); [ -n "${ps// /}" ] && { echo "== drain before $lab: still alive $ps: KILL"; kill -KILL $ps 2>/dev/null
      local k=0; while [ $k -lt 60 ]; do sleep 5; k=$((k + 5)); ps=$(tagpids | tr '\n' ' '); [ -z "${ps// /}" ] && break; done; }
  fi
  ps=$(tagpids | tr '\n' ' ')
  [ -z "${ps// /}" ] || { echo "== STOP: drain before $lab: processes $ps survive KILL"; return 1; }
  if [ -n "$SIM" ]; then echo "== drain before $lab: no leftover process (simulation: GPU check skipped)  $(date)"; return 0; fi
  while ! gpu_used q || [ "$GPU_USED" -gt "$GPU_MAX" ]; do     # our leftovers free their memory: wait, then decide
    [ $t -ge "${C3D_DRAIN_MAX_S:-600}" ] && break
    sleep 10; t=$((t + 10))
  done
  echo "== drain before $lab: no leftover process (waited $t s for the GPU memory)"
  gpu_clean "$lab"
}
simrc() { local v="C3D_SIM_RC_$1"; echo "${!v:-0}"; }
stub() {        # stub <name>: the simulation's component: a tagged orphan left behind (the drain must kill it), rc C3D_SIM_RC_<name>
  local nm=$1
  echo "== SIM component $nm start  $(date +%T.%N)"
  ( sleep 900 & ) ; sleep "${C3D_SIM_SLEEP:-2}"
  echo "== SIM component $nm end rc $(simrc $nm)  $(date +%T.%N)"; return "$(simrc $nm)"
}
groups() { echo "$1" | tr '/' '\n' | while read -r g; do g=$(echo $g | tr '+' ' '); [ -n "$g" ] && echo "$g"; done; }
# time-out shim for stage 1 (unchanged from the shared design: every `timeout S cmd` x C3_TO_SCALE)
SHIM=$POOLR/shim_$SEG; mkdir -p "$SHIM"
printf '#!/bin/bash\nd=$1; shift\ncase $d in *[!0-9]*|"") exec /usr/bin/timeout "$d" "$@";; esac\nexec /usr/bin/timeout $((d * ${C3_TO_SCALE:-2})) "$@"\n' > "$SHIM/timeout"
chmod +x "$SHIM/timeout"
# ------------------------------------------------------------------------------------------------ stage 1: the gates
runC() { if [ -n "$SIM" ]; then ( export C3D_TAG="$SEG:C"; stub C ) >> "$LOG/stage1_C.log" 2>&1; return; fi
         bgwait env C3D_TAG="$SEG:C" PATH="$SHIM:$PATH" S5_CODE_ROOT="$TC" LQ_OUT="$RUN/stage1_lq" LQ_MAX_RESTARTS=60 \
           bash "$TC/experiments/S5_3d/lowq_new_cases/lq.slurm" >> "$LOG/stage1_C.log" 2>&1; }
runD() { if [ -n "$SIM" ]; then ( export C3D_TAG="$SEG:D"; stub D ) >> "$LOG/stage1_D.log" 2>&1; return; fi
         bgwait env C3D_TAG="$SEG:D" PATH="$SHIM:$PATH" S5_CODE_ROOT="$TD" SPV_OUT="$RUN/stage1_spv" SPV_MAX_RESTARTS=60 \
           bash "$TD/experiments/S5_3d/smooth_positivity/spv.slurm" >> "$LOG/stage1_D.log" 2>&1; }
if [ ! -f "$ST/stage1.done" ]; then
  echo "== STAGE 1 [$SCHED1]  $(date)"
  mapfile -t G1 < <(groups "$SCHED1")
  for g in "${G1[@]}"; do
    todo=; for x in $g; do [ -f "$ST/$x.rc" ] && echo "== stage 1: $x finished earlier (rc $(cat $ST/$x.rc)), not rerun" || todo="$todo $x"; done
    [ -n "$todo" ] || continue
    drain "stage-1 group [$todo ]" || exit 3
    echo "== stage 1 group [$todo ] start  $(date)"
    pids=; for x in $todo; do ( run$x; echo $? > "$ST/$x.rc" ) & pids="$pids $!"; done
    for p in $pids; do while kill -0 $p 2>/dev/null; do wait $p; done; done
    for x in $todo; do echo "== stage 1: $x rc $(cat $ST/$x.rc)  $(date)"; done
  done
  for x in C D; do
    if [ "$(cat $ST/$x.rc)" != 0 ] && [ ! -f "$ST/$x.solo.rc" ]; then
      echo "== stage 1: $x ended rc $(cat $ST/$x.rc): rerun ALONE once (resume)  $(date)"
      # a dirty GPU here would fail the solo rerun and freeze membership: STOP before any marker is written (D2)
      drain "the rerun alone of $x" || { mv "$ST/$x.rc" "$ST/$x.rc.dirtygpu_$SEG"; exit 3; }
      run$x; echo $? > "$ST/$x.solo.rc"; echo "== stage 1: $x alone rc $(cat $ST/$x.solo.rc)"
    fi
  done
  # a GPU that became dirty during stage 1 means the stage-1 records may be environment failures: no stage1.done,
  # no membership; the failed component's rc files are set aside so a resumed segment reruns it (D2)
  if ! drain "stage1.done"; then
    for x in C D; do f=$ST/$x.solo.rc; [ -f "$f" ] || f=$ST/$x.rc        # decide by the FINAL rc (solo, else shared)
      [ "$(cat "$f" 2>/dev/null)" = 0 ] && continue
      for g in "$ST/$x.rc" "$ST/$x.solo.rc"; do [ -f "$g" ] && mv "$g" "$g.dirtygpu_$SEG"; done; done
    exit 3
  fi
  touch "$ST/stage1.done"
fi
s1rc() { [ -f "$ST/$1.solo.rc" ] && cat "$ST/$1.solo.rc" || cat "$ST/$1.rc" 2>/dev/null || echo 99; }
S1FAIL=; [ "$(s1rc C)" != 0 ] && [ "$(s1rc D)" != 0 ] && S1FAIL=1
[ -n "$S1FAIL" ] && echo "== stage 1: EVERY component failed (C rc $(s1rc C), D rc $(s1rc D)): the job will exit non-zero"
MEM=$ST/membership.json
if [ -n "$SIM" ]; then
  [ -f "$MEM" ] || $PY -c "import json, sys; d = sys.argv[1] == '1'; c = [x for x in sys.argv[2].split(',') if x]
json.dump({'membership': {'A_sfc_lf0': True, 'B_sfc_soft': True, 'D_spc_lf0': d, 'D_spc_soft': d, 'C_lqc_lf0': c, 'C_lqc_soft': c}}, open(sys.argv[3], 'w'))" \
    "${C3D_SIM_D:-0}" "${C3D_SIM_C:-}" "$MEM"
  echo "== SIM: membership from C3D_SIM_D / C3D_SIM_C (c3_gates.py not run)"
else
  $PY -B "$TXS/experiments/S5_3d/combined_3d/code/c3_gates.py" --lq-tree "$TC" --lq-out "$RUN/stage1_lq" \
      --spv-out "$RUN/stage1_spv" --record "$ST" || { echo "== STOP: c3_gates refused"; exit 5; }
fi
mval() { $PY -c "import json, sys; v = json.load(open(sys.argv[1]))['membership'][sys.argv[2]]; print(','.join(v) if isinstance(v, list) else ('1' if v else ''))" "$MEM" "$1"; }
DMEM=$(mval D_spc_soft); CMEM=$(mval C_lqc_soft)
echo "== membership (run record $MEM): A, B always; D arms $([ -n "$DMEM" ] && echo ON || echo off); new cases [${CMEM}]"
LQCASES=""; for c in ${CMEM//,/ }; do LQCASES="$LQCASES ${c}_64"; done
# ------------------------------------------------------------------------------------------------ stage 2
PRICE_NEW=$RUN/prices
lqenv() { echo "C3D_LQ_SCREEN=$RUN/stage1_lq C3D_LQ_CASES=$CMEM C3D_LQ_ROOT=$POOLR/$1/lq"; }
for c in $LQCASES; do
  [ -f "$ST/prices_$c.rc" ] && [ "$(cat $ST/prices_$c.rc)" = 0 ] && continue
  drain "prices $c" || exit 3
  echo "== prices $c (alone on the GPU)  $(date)"
  if [ -n "$SIM" ]; then ( export C3D_TAG="$SEG:prices_$c"; stub "prices_$c" ) >> "$LOG/prices_$c.log" 2>&1
  else
  ( cd "$TXS" && bgwait env C3D_TAG="$SEG:prices_$c" $(lqenv C_lqc_soft) XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=$PRICES_FRAC \
      S5_CODE_ROOT="$TXS" S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments \
      HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments \
      $PY -B experiments/S5_3d/combined_3d/code/lqc.py prices --case "$c" --price-root "$PRICE_NEW" ) >> "$LOG/prices_$c.log" 2>&1
  fi
  echo $? > "$ST/prices_$c.rc"; echo "== prices $c rc $(cat $ST/prices_$c.rc)"
done
SEM=$POOLR/sem_$SEG; mkdir -p "$SEM"
cp "$TXS/experiments/S5_3d/combined_3d/code/sitecustomize.py" "$SEM/sitecustomize.py"
SEMENV="C3D_SEM_DIR=$SEM C3D_SLOTS=${C3D_SLOTS:-4} PYTHONPATH=$SEM"
declare -A CH
chain_sfc() {   # chain_sfc <name> <tree>: the full job's own script
  local nm=$1 t=$2
  env $SEMENV C3D_CHAIN=$nm S5_CODE_ROOT="$t" SFC_OUT="$RUN/$nm" SFC_WORK="$POOLR/$nm/work" \
      FOC_LASTFIELD="$POOLR/$nm/lastfield" SFC_MAX_RESTARTS=60 SFC_SLOTS=$SFC_SLOTS_C3D \
      bash "$t/experiments/S5_3d/smooth_flux_cmp/sfc.slurm"
}
chain_x() {     # chain_x <name> <tree> <driver> [env ...]: a gated chain (c3_chain.sh)
  local nm=$1 t=$2 drv=$3; shift 3
  env $SEMENV C3D_CHAIN=$nm "$@" D="$t" DRV="$drv" OUT="$RUN/$nm" WORK="$POOLR/$nm/work" FOC_LASTFIELD="$POOLR/$nm/lastfield" \
      SG="$RUN/$nm/stock_gate" G10OUT="$G10OUT" PREVOUT="$PREVOUT" OLDF="$OLDF" PY="$PY" \
      bash "$t/experiments/S5_3d/combined_3d/code/c3_chain.sh"
}
launch() {      # launch <name> <function and args>: start one chain in the background (tagged); CH[name] = its pid
  local nm=$1; shift
  if [ -f "$ST/$nm.rc" ]; then echo "== chain $nm: finished earlier (rc $(cat $ST/$nm.rc)), not rerun"; return 0; fi
  for c in $LQCASES; do case $nm in C_*) [ "$(cat $ST/prices_$c.rc 2>/dev/null)" = 0 ] || { echo "== chain $nm: no price table for $c: not launched"; echo 8 > "$ST/$nm.rc"; return 0; };; esac; done
  mkdir -p "$RUN/$nm"; touch "$SEM/active_$nm"
  if [ -n "$SIM" ]; then set -- stub "$nm"; fi
  ( export C3D_TAG="$SEG:$nm"; "$@" >> "$LOG/chain_$nm.log" 2>&1; r=$?; echo $r > "$ST/$nm.rc"; touch "$SEM/done_$nm"; echo "== chain $nm ended rc $r  $(date)" ) &
  CH[$nm]=$!; echo "== chain $nm launched (pid $!)  $(date)"
}
member() {      # member <name>: 0 iff the chain is in this run's membership
  case $1 in A_sfc_lf0|B_sfc_soft) return 0;; D_spc_*) [ -n "$DMEM" ];; C_lqc_*) [ -n "$LQCASES" ];; *) return 1;; esac
}
start_chain() {
  case $1 in
    A_sfc_lf0) launch A_sfc_lf0 chain_sfc A_sfc_lf0 "$TA";;
    B_sfc_soft) launch B_sfc_soft chain_sfc B_sfc_soft "$TB";;
    D_spc_lf0) launch D_spc_lf0 chain_x D_spc_lf0 "$TXL" spc.py PRICE_ROOT="$PRICE_OLD";;
    D_spc_soft) launch D_spc_soft chain_x D_spc_soft "$TXS" spc.py PRICE_ROOT="$PRICE_OLD";;
    C_lqc_lf0) launch C_lqc_lf0 chain_x C_lqc_lf0 "$TXL" lqc.py PRICE_ROOT="$PRICE_NEW" $(lqenv C_lqc_lf0);;
    C_lqc_soft) launch C_lqc_soft chain_x C_lqc_soft "$TXS" lqc.py PRICE_ROOT="$PRICE_NEW" $(lqenv C_lqc_soft);;
  esac
}
echo "== STAGE 2 [$SCHED2]  $(date)"
mapfile -t G2 < <(groups "$SCHED2")
for g in "${G2[@]}"; do
  todo=; for nm in $g; do member $nm || continue
    [ -f "$ST/$nm.rc" ] && { echo "== chain $nm: finished earlier (rc $(cat $ST/$nm.rc)), not rerun"; continue; }; todo="$todo $nm"; done
  [ -n "$todo" ] || continue
  drain "stage-2 group [$todo ]" || exit 3
  CH=(); for nm in $todo; do start_chain $nm; done
  for p in "${CH[@]:-}"; do [ -n "$p" ] || continue; while kill -0 $p 2>/dev/null; do wait $p; done; done
  echo "== stage 2 group [$todo ] done  $(date)"
done
drain "the end of the job" > /dev/null 2>&1 || echo "== note: the GPU was not empty at the end of the job (or a leftover survived)"
echo "== STAGE 2 done  $(date)"
S2N=0; S2OK=0
for nm in A_sfc_lf0 B_sfc_soft D_spc_lf0 D_spc_soft C_lqc_lf0 C_lqc_soft; do
  member $nm || continue; S2N=$((S2N + 1)); [ "$(cat $ST/$nm.rc 2>/dev/null)" = 0 ] && S2OK=$((S2OK + 1)); done
S2FAIL=; [ $S2N -gt 0 ] && [ $S2OK = 0 ] && S2FAIL=1
RC=0; [ -n "$S1FAIL" ] && RC=9; [ -n "$S2FAIL" ] && RC=$([ -n "$S1FAIL" ] && echo 11 || echo 10)
{ echo "# Combined 3-D job: chain results ($(date))"; echo; echo "schedule: stage 1 [$SCHED1]  stage 2 [$SCHED2]"; echo
  echo "membership: $(cat $MEM)"; echo
  for f in "$ST"/*.rc; do echo "- $(basename $f .rc): rc $(cat $f)"; done; echo
  echo "stage 1: $([ -n "$S1FAIL" ] && echo 'EVERY component failed' || echo 'at least one component passed its run')"
  echo "stage 2: $S2OK of $S2N member chains rc 0"
  echo "job exit code: $RC (0 ok; 9 every stage-1 component failed; 10 every stage-2 chain failed; 11 both)"; } > "$RUN/C3D_STATUS.md"
cat "$RUN/C3D_STATUS.md"
exit $RC
