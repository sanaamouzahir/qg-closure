#!/bin/bash
# OOD-member campaign (Sanaa 2026-08-04): 4 held-out simulations for the
# SGS_closure_ensemble_noreflection, each changing EXACTLY ONE thing vs its
# control member (nr3 conventions, read from the members' .hydra/overrides):
#   FPSub-sail_3900  : DARPA suboff+sail redo at Re_D 3900 (was nu=5e-3 -> Re 503).
#                      Physics/grid/save = the FPCape-const reference config
#                      (dt 1.25e-4, T 120, save 3600, nu 6.4443e-4, penalty/sponge
#                      1.025, width/seam 0.1, sigma_max 1/(dt*penalty), f64 2048^2).
#   FPSub_3900       : identical, sail removed (scenario flow_past_suboff, mask
#                      suboff2d) + bc swapped to lrs like the nr campaign did.
#   FPC-const_10000  : FPC-const verbatim, ONLY Re changes 3900 -> 10000 via the
#                      table convention U = (2/3900)*Re (U 2.0 -> 5.128, nu fixed)
#                      -- the ensemble's Re axis IS the inlet-U axis.
#   FPCape-sine_Phalf: FPCape-sine verbatim, ONLY the sine period halves
#                      (P = 7.47998 = 2.5*T_shed; chirp charter caps OOD at P/3,
#                      so half-period sits inside the sanctioned OOD band).
# Chain per member: sim -> rerender -> build(4,8) -> mail, as launch_noreflection.sh.
set -uo pipefail
B=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-simple-package-stable/src/qg
N=$B/outputs/SGS_closure_ensemble_noreflection
SGS=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-sgs-closure
ML=$SGS/ml_closure
P=/gdata/projects/ml_scope/Closure_modeling/QG-closure/reporting/pending_mail
mkdir -p $B/logs $P
cd $B

# --- inlet tables (front-end, seconds; modulation.py = charter generator) ----
source /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env-piff/bin/activate
mkdir -p $N/FPSub-sail_3900 $N/FPSub_3900 $N/FPC-const_10000 $N/FPCape-sine_Phalf
cp $N/FPCape-const/U_of_t.npz $N/FPSub-sail_3900/U_of_t.npz   # const U=2, dt 1.25e-4, T 120
cp $N/FPCape-const/U_of_t.npz $N/FPSub_3900/U_of_t.npz
python $SGS/training/modulation.py --signal const --dt 2.5e-4 --T 120 --t-wait 30 \
    --re-const 10000 --out $N/FPC-const_10000/U_of_t.npz || exit 1
python $SGS/training/modulation.py --signal sine --dt 1.25e-4 --T 120 --t-wait 30 \
    --p-sine 7.47998250854713 --seed 20260707 \
    --out $N/FPCape-sine_Phalf/U_of_t.npz || exit 1

launch_chain () {  # $1=member  $2=ARGS
  local M=$1 ARGS=$2
  local JS JR JB
  JS=$(qsub -terse -N ood_$M -o logs/ood_$M.log -j y -q ibgpu.q -l gpu=1 qg_job.sh $ARGS)
  if [ -z "$JS" ]; then echo "$M: sim qsub FAILED -- chain skipped"; return 1; fi
  JR=$(qsub -terse -N oodr_$M -o logs/oodr_$M.log -j y -q ibgpu.q -l gpu=1 -hold_jid $JS <<JEOF
#!/bin/bash
#\$ -S /bin/bash
#\$ -cwd
source /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env-piff/bin/activate
cd $B && python rerender_videos.py outputs/SGS_closure_ensemble_noreflection/$M --name DNS
JEOF
)
  JB=$(qsub -terse -N oodb_$M -o logs/oodb_$M.log -j y -q ibgpu.q -l gpu=1 -hold_jid $JS,$JR <<JEOF
#!/bin/bash
#\$ -S /bin/bash
#\$ -cwd
source /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env-piff/bin/activate
cd $ML && python compute_pi_ff_gaussian_rebuild.py $N/$M --scales 4 8
RC=\$?
{ echo "To: sanaamz@mit.edu"; echo "Subject: [QG][LANDED][sgs] OOD member $M complete (sim+render+build s4+s8, rc=\$RC)"; echo; echo "$N/$M"; } > $P/ood_${M}_\$\$.mail
JEOF
)
  echo "$M sim=$JS rr=$JR build=$JB"
}

# --- 1. FPSub-sail_3900 ------------------------------------------------------
M=FPSub-sail_3900
ARGS="scenario=flow_past_suboff_sail_lrs qg.time.dt=1.25e-4 qg.time.T=120 qg.pde.nu=6.4443e-4 qg.pde.penalty=1.025 qg.grid.precision=float64 qg.grid.Nx=2048 qg.grid.Ny=2048 qg.time.save_rate=3600 qg.bc.sponge=1.025 qg.bc.width=0.1 qg.bc.seam_width=0.1 qg.bc.sigma_max=7804.878048780489 +qg.bc.inlet_table=$N/$M/U_of_t.npz +qg.diag.scalar_rate=10 +qg.diag.flush_every=500 +qg.diag.out=$N/$M/scalars.npz +qg.diag.length=1.2566 hydra.run.dir=outputs/SGS_closure_ensemble_noreflection/$M"
launch_chain $M "$ARGS"

# --- 2. FPSub_3900 (no sail; flow_past_suboff has the rtd bc -> swap to lrs,
#        ADD the lrs-only keys, exactly as the nr campaign's override pattern) --
M=FPSub_3900
ARGS="scenario=flow_past_suboff qg.bc.function=const-outlet-vorticity-lrs +qg.bc.x_left=0.05 +qg.bc.seam_width=0.1 +qg.bc.sigma_max=7804.878048780489 qg.time.dt=1.25e-4 qg.time.T=120 qg.pde.nu=6.4443e-4 qg.pde.penalty=1.025 qg.grid.precision=float64 qg.grid.Nx=2048 qg.grid.Ny=2048 qg.time.save_rate=3600 qg.bc.sponge=1.025 qg.bc.width=0.1 +qg.bc.inlet_table=$N/$M/U_of_t.npz +qg.diag.scalar_rate=10 +qg.diag.flush_every=500 +qg.diag.out=$N/$M/scalars.npz +qg.diag.length=1.2566 hydra.run.dir=outputs/SGS_closure_ensemble_noreflection/$M"
launch_chain $M "$ARGS"

# --- 3. FPC-const_10000 (FPC-const verbatim; Re via the table, nu UNCHANGED) --
M=FPC-const_10000
ARGS="scenario=flow_past_cylinder_sponge qg.time.dt=2.5e-4 qg.time.T=120 qg.pde.nu=6.4443e-4 qg.grid.precision=float64 qg.grid.Nx=2048 qg.grid.Ny=2048 qg.time.save_rate=1080 +qg.bc.inlet_table=$N/$M/U_of_t.npz +qg.diag.scalar_rate=10 +qg.diag.out=$N/$M/scalars.npz qg.bc.function=const-outlet-vorticity-lrs +qg.bc.x_left=0.05 +qg.bc.seam_width=0.025 +qg.bc.sigma_max=3200.0 hydra.run.dir=outputs/SGS_closure_ensemble_noreflection/$M"
launch_chain $M "$ARGS"

# --- 4. FPCape-sine_Phalf (FPCape-sine verbatim; only the table differs) ------
M=FPCape-sine_Phalf
ARGS="scenario=flow_past_cape qg.time.dt=1.25e-4 qg.time.T=120 qg.pde.nu=6.4443e-4 qg.grid.precision=float64 qg.grid.Nx=2048 qg.grid.Ny=2048 qg.time.save_rate=3600 +qg.bc.inlet_table=$N/$M/U_of_t.npz +qg.diag.scalar_rate=10 +qg.diag.flush_every=500 +qg.diag.out=$N/$M/scalars.npz +qg.diag.length=1.0 +qg.diag.probes=[[6.0265,4.0],[7.0265,4.0],[8.0265,4.0],[6.0265,4.5],[6.0265,3.5],[6.0265,2.0]] qg.bc.function=const-outlet-vorticity-lrs +qg.bc.x_left=0.05 +qg.bc.seam_width=0.1 +qg.bc.sigma_max=7804.878048780489 hydra.run.dir=outputs/SGS_closure_ensemble_noreflection/$M"
launch_chain $M "$ARGS"
