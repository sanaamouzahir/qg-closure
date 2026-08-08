#!/bin/bash
# launch_newcases.sh - the two NEW noreflection DNS members (Sanaa approved
# 2026-08-07), LONG horizon: >= 30 shedding periods of developed flow.
#
#   FPCape-const_short : area-preserving SHORT/FAT cape (y_scale 4 -> 2.666667,
#                        x_scale 1 -> 1.5, x_support unchanged).  Aspect ratio
#                        h/w_1/2 3.076 -> 1.371 is the ONLY variable; D, T_shed,
#                        Re_D held to 0.52%.  nu unchanged.
#   FPSub-sail_6000    : the EXISTING suboff+sail body at Re_D 6000 via nu
#                        (4.1886667e-4), NOT via U -- raising U would shorten
#                        T_shed and raise CFL.
#
# HORIZON (computed from each case's own D and U = 2, St = 0.21):
#   cape  T_shed = D/(0.21 U) = 2.6609876581600522/0.42 = 6.335685
#         T = 220.5  -> 30.07 usable periods above t_usable_lo = 30.0
#   sub   T_shed = 3.9197/0.42 = 9.332619
#         T = 310.0  -> 30.00 usable periods above t_usable_lo = 30.0
# t_usable_lo = 30.0 is nr_make_manifest.py's spin-up cutoff -- the STRICTEST
# floor in circulation (the family developed-flow floors are 18.0 cape /
# 7.65 sub), so >= 30 periods holds under either convention.
#
# NO RESTART CHAINING, deliberately (measured 2026-08-07):
#   * ibgpu.q has h_rt = s_rt = INFINITY -- there is no job time constraint,
#     which was the condition Sanaa attached to chaining.
#   * a from_file restart is NOT bit-exact: AB2's history is an unserialized
#     module-level singleton (qg.solver.integrator.imex.AB2.cache), so a fresh
#     process silently degrades step 1 to AB1.
#   * there is no start-time offset key; every segment's stored `times`
#     restarts at 0, and refilter_specg_fleet.py hard-asserts
#     times[i] == (i+1)*save_rate*dt absolutely.  No stitcher exists.
#   One continuous run per member is therefore both cheaper AND the only path
#   that yields a pipeline-compliant product.
#
# STABILITY GATE (must PASS before this script is run):
#   S = (5/12)(k_cut |U|_max dt)^4 / (nu k_cut^2 dt),  k_cut = 241.359 (L019).
#   |U|_max measured on the rig valid population from stored fields by
#   ml_closure/newcase_preflight.py `flow --scan-stride`.  S ~ dt^3, so if a
#   case scores above 0.8 its dt is HALVED here (and save_rate DOUBLED, to
#   hold the stored cadence at 0.45 t) -- see DT_/SR_ below.
#
# NaN policy (scripts/sge/CLAUDE.md, L018).  Every scan uses --run-gate,
# NOT the default mode.  Measured 2026-08-07: FPSub-sail_3900, an accepted
# clean 120 t production member, FAILS the default scan on U_cyl/Re_cyl from
# RECORD 0 -- they are cylinder diagnostics that never apply to a suboff
# body.  A default-mode gate would build every cape product and no submarine
# product, forever, for a reason unrelated to the solution.  --run-gate fails
# on NaN that ONSETS after record 0 (plus any NaN in E/Z).  Validated against
# the ledger: FPC-ramp onset record 34380 -> t = 85.95 and FPCape-ramp onset
# record 48825 -> t = 61.03, both reproducing their recorded death times.
#
# Three layers:
#   1. LIVE guard job polls scalars.npz with scan_nans.py and qdel's the
#      solver within one poll period of the onset.  A qdel'd solver never
#      reaches its np.save, so no raw NaN frames are written at all.
#   2. post-sim scalars-only scan, recorded in NAN_STATUS.txt.
#   3. an INDEPENDENT re-check of the same scan at the head of EVERY
#      downstream body.
# Layer 3 is not belt-and-braces, it is the actual gate.  SGE's `-hold_jid`
# releases a child when the parent LEAVES THE QUEUE, whatever its exit
# status -- it orders jobs, it does not gate them, and there is no
# exit-code propagation to ask for.  A gate built on -hold_jid alone would
# have let the refilter run on a NaN'd record and then mailed [LANDED]
# (this defect is live in launch_10k4096.sh:35,43 and is NOT fixed here).
# So each downstream body re-runs scan_nans.py itself and exits before
# doing any work if it fails.  Consequence: these members cannot end in the
# failed-member state where the refiltered product is truncated to clean
# frames while raw DNS.npy/DNS_FR.npz still hold NaN past the last clean
# one -- either the record is wholly clean, or NO product exists and
# NAN_STATUS.txt says why.
#
# Usage:  ./launch_newcases.sh <commit-sha> [member]   (run FROM scripts/sge/)
#   [member] optional: launch ONLY that member.  The two cases clear their
#   stability gates at different times (their preflights differ in length),
#   and there is no reason to hold a cleared case behind an uncleared one.
set -uo pipefail

COMMIT=${1:?usage: launch_newcases.sh <commit-sha> [member]}
ONLY=${2:-}

QG_ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
B=$QG_ROOT/qg-simple-package-stable/src/qg
N=$B/outputs/SGS_closure_ensemble_noreflection
SGS=$QG_ROOT/qg-sgs-closure
ML=$SGS/ml_closure
SGE=$SGS/scripts/sge
P=$QG_ROOT/reporting/pending_mail
LOGS=$SGS/logs
mkdir -p "$B/logs" "$P" "$LOGS"

# --- per-case dt / save_rate (save_rate chosen so dt*save_rate = 0.45 t, the
#     ensemble's stored cadence, whatever dt the gate selected) -------------
DT_cape=1.25e-4 ;  SR_cape=3600
DT_sub=1.25e-4  ;  SR_sub=3600

# ---------------------------------------------------------------------------
launch_chain () {   # $1 = member   $2 = ARGS
  local M=$1 ARGS=$2 JS JG JN JR JB JM
  if [ -n "$ONLY" ] && [ "$ONLY" != "$M" ]; then
      echo "$M: skipped (ONLY=$ONLY)"; return 0
  fi
  cd "$B"

  # 1. the simulation (existing worker, args verbatim)
  JS=$(qsub -terse -N nc_$M -o logs/nc_$M.log -j y -q ibgpu.q -l gpu=1 \
            qg_job.sh $ARGS)
  if [ -z "$JS" ]; then echo "$M: sim qsub FAILED -- chain skipped"; return 1; fi

  # 2. LIVE NaN guard.  Polls the atomically-rewritten scalars.npz with the
  #    L018 tool (scan_nans.py, exit 2 = NaN) and qdel's the solver the moment
  #    it goes non-finite -- no further compute wasted.  Exits when the sim
  #    leaves the queue.  No python heredoc (L017): the payload is a file.
  JG=$(qsub -terse -N ncg_$M -o logs/ncg_$M.log -j y -q all.q <<JEOF
#!/bin/bash
#\$ -S /bin/bash
#\$ -cwd
source $QG_ROOT/qg-env/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S=$N/$M/scalars.npz
POLLS=0
while qstat -j $JS >/dev/null 2>&1; do
    POLLS=\$((POLLS+1))
    [ \$POLLS -gt 2016 ] && { echo "[NAN-GUARD] poll cap hit"; break; }
    sleep 300
    [ -f "\$S" ] || continue
    python $B/scan_nans.py --run-gate "\$S" >/dev/null 2>&1
    if [ \$? -eq 2 ]; then
        echo "[NAN-GUARD] non-finite in \$S at \$(date -u +%FT%TZ) -- qdel $JS"
        qdel $JS
        { echo "To: sanaamz@mit.edu";
          echo "Subject: [QG][MONITOR][sgs] NaN-KILL: $M (job $JS)";
          echo; echo "run dir: $N/$M"; } > $P/nankill_${M}_\$\$.mail
        exit 2
    fi
done
echo "[NAN-GUARD] $M: sim left the queue, standing down"
JEOF
)

  # 3. post-sim scalars-only NaN scan -> NAN_STATUS.txt (the RECORD; the gate
  #    itself is the re-check at the head of steps 4-6, see the header).
  JN=$(qsub -terse -N ncn_$M -o logs/ncn_$M.log -j y -q all.q -hold_jid $JS <<JEOF
#!/bin/bash
#\$ -S /bin/bash
#\$ -cwd
source $QG_ROOT/qg-env/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python $B/scan_nans.py --run-gate $N/$M/scalars.npz > $N/$M/NAN_STATUS.txt 2>&1
RC=\$?
echo "exit \$RC" >> $N/$M/NAN_STATUS.txt
cat $N/$M/NAN_STATUS.txt
if [ \$RC -ne 0 ]; then
  { echo "To: sanaamz\@mit.edu";
    echo "Subject: [QG][NAN-GATE][sgs] $M FAILED the L018 scan -- NO product built";
    echo; cat $N/$M/NAN_STATUS.txt; } > $P/nangate_${M}_\$\$.mail
fi
exit \$RC
JEOF
)

  # 4. videos -- GATED by its own scan (see header: -hold_jid is ordering only)
  JR=$(qsub -terse -N ncr_$M -o logs/ncr_$M.log -j y -q ibgpu.q -l gpu=1 -hold_jid $JN <<JEOF
#!/bin/bash
#\$ -S /bin/bash
#\$ -cwd
source $QG_ROOT/qg-env-piff/bin/activate
python $B/scan_nans.py --run-gate $N/$M/scalars.npz >/dev/null 2>&1 \
  || { echo "[gate] $M: scalars not NaN-clean -- skipping rerender"; exit 0; }
cd $B && python rerender_videos.py outputs/SGS_closure_ensemble_noreflection/$M --name DNS
JEOF
)

  # 5. THE product: DNS_LES_s8_specg_jac32_dl15.npz -- GATED, then the
  #    existing fleet job script is exec'd VERBATIM (it sets its own env and
  #    OMP cap; no duplicate of the refilter invocation is created here).
  JB=$(qsub -terse -N ncb_$M -o logs/ncb_$M.log -j y -q all.q -cwd -V -hold_jid $JN <<JEOF
#!/bin/bash
#\$ -S /bin/bash
#\$ -cwd
source $QG_ROOT/qg-env/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python $B/scan_nans.py --run-gate $N/$M/scalars.npz >/dev/null 2>&1 \
  || { echo "[gate] $M: scalars not NaN-clean -- NO product built"; exit 0; }
exec bash $SGE/refilter_fleet_job.sh $N/$M --commit $COMMIT
JEOF
)

  # 6. manifest + landing mail -- GATED
  JM=$(qsub -terse -N ncm_$M -o logs/ncm_$M.log -j y -q all.q -hold_jid $JB <<JEOF
#!/bin/bash
#\$ -S /bin/bash
#\$ -cwd
source $QG_ROOT/qg-env/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python $B/scan_nans.py --run-gate $N/$M/scalars.npz >/dev/null 2>&1 \
  || { echo "[gate] $M: scalars not NaN-clean -- no manifest, no LANDED mail"; exit 0; }
cd $ML && python nr_make_manifest.py $N/$M --scale 8 --variant specg_jac32_dl15
RC=\$?
{ echo "To: sanaamz\@mit.edu";
  echo "Subject: [QG][LANDED][sgs] new DNS member $M complete (sim+scan+render+refilter+manifest, rc=\$RC)";
  echo; echo "$N/$M"; echo; cat $N/$M/NAN_STATUS.txt 2>/dev/null; } \
  > $P/newcase_${M}_\$\$.mail
JEOF
)

  echo "$M  sim=$JS  nanguard=$JG  nangate=$JN  render=$JR  refilter=$JB  manifest=$JM"
}

# --- (a) FPCape-const_short --------------------------------------------------
# probes: FPCape-const's convention scaled by the new (x_s, y_s) so the two
# capes' probe rows are geometrically homologous -- x_c + {1,2,3} x_s at the
# tip height y_s, plus a vertical trio at x_c + x_s.  Diagnostics only; they
# never touch the solution.
M=FPCape-const_short
ARGS="scenario=flow_past_cape qg.time.dt=$DT_cape qg.time.T=220.5 qg.pde.nu=6.4443e-4 \
qg.grid.precision=float64 qg.grid.device=cuda qg.grid.Nx=2048 qg.grid.Ny=2048 \
qg.time.save_rate=$SR_cape qg.mask.y_scale=2.6666666666666665 qg.mask.x_scale=1.5 \
+qg.bc.inlet_table=$N/$M/U_of_t.npz +qg.diag.scalar_rate=10 +qg.diag.flush_every=500 \
+qg.diag.out=$N/$M/scalars.npz +qg.diag.length=1.5 \
+qg.diag.probes=[[6.5265,2.6666667],[8.0265,2.6666667],[9.5265,2.6666667],[6.5265,3.0],[6.5265,2.3333333],[6.5265,1.3333333]] \
qg.bc.function=const-outlet-vorticity-lrs +qg.bc.x_left=0.05 +qg.bc.seam_width=0.1 \
+qg.bc.sigma_max=7804.878048780489 \
hydra.run.dir=outputs/SGS_closure_ensemble_noreflection/$M"
launch_chain $M "$ARGS"

# --- (b) FPSub-sail_6000 -----------------------------------------------------
# NOTE (L010, flagged not silently fixed): U_of_t.npz's `Re` column reads 3900
# for this member, because in this ensemble Re IS the inlet-U axis
# (U = (2/3900) Re) and U is deliberately held at 2.  The PHYSICAL Re_D = 6000
# is carried by nu alone.  Downstream, dataset_piff's conditioning
# zeta = (Re(t) - 3900)/1700 therefore reads 0 -- correct as a statement about
# the inflow, and exactly what makes this an OOD member.
M=FPSub-sail_6000
ARGS="scenario=flow_past_suboff_sail_lrs qg.time.dt=$DT_sub qg.time.T=310.0 \
qg.pde.nu=4.1886666666666667e-4 qg.pde.penalty=1.025 qg.grid.precision=float64 \
qg.grid.device=cuda qg.grid.Nx=2048 qg.grid.Ny=2048 qg.time.save_rate=$SR_sub \
qg.bc.sponge=1.025 qg.bc.width=0.1 qg.bc.seam_width=0.1 \
qg.bc.sigma_max=7804.878048780489 +qg.bc.inlet_table=$N/$M/U_of_t.npz \
+qg.diag.scalar_rate=10 +qg.diag.flush_every=500 +qg.diag.out=$N/$M/scalars.npz \
+qg.diag.length=1.2566 \
hydra.run.dir=outputs/SGS_closure_ensemble_noreflection/$M"
launch_chain $M "$ARGS"
