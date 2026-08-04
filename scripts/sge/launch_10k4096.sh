#!/bin/bash
# FPC-const_10000 REDO at 4096^2 (Sanaa 2026-08-04): the 2048^2 attempt was
# unresolved (delta ~ 1 dx at Re 1e4, NaN from t=0.12, qdel'd). dt halved
# to 1.25e-4 (CFL 0.105 at U=5.13), sigma_max = 1/(dt*penalty) = 6400,
# save interval 0.45 kept. Chain: sim -> L018 NaN scan GATE -> rerender ->
# build -> mail.
set -uo pipefail
B=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-simple-package-stable/src/qg
N=$B/outputs/SGS_closure_ensemble_noreflection
SGS=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-sgs-closure
ML=$SGS/ml_closure
P=/gdata/projects/ml_scope/Closure_modeling/QG-closure/reporting/pending_mail
cd $B
M=FPC-const_10000_4096
mkdir -p $N/$M $B/logs $P
source /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env-piff/bin/activate
python $SGS/training/modulation.py --signal const --dt 1.25e-4 --T 120 --t-wait 30 \
    --re-const 10000 --out $N/$M/U_of_t.npz || exit 1
ARGS="scenario=flow_past_cylinder_sponge qg.time.dt=1.25e-4 qg.time.T=120 qg.pde.nu=6.4443e-4 qg.grid.precision=float64 qg.grid.Nx=4096 qg.grid.Ny=4096 qg.time.save_rate=3600 +qg.bc.inlet_table=$N/$M/U_of_t.npz +qg.diag.scalar_rate=10 +qg.diag.out=$N/$M/scalars.npz qg.bc.function=const-outlet-vorticity-lrs +qg.bc.x_left=0.05 +qg.bc.seam_width=0.025 +qg.bc.sigma_max=6400.0 hydra.run.dir=outputs/SGS_closure_ensemble_noreflection/$M"
JS=$(qsub -terse -N ood_$M -o logs/ood_$M.log -j y -q ibgpu.q -l gpu=1 qg_job.sh $ARGS)
if [ -z "$JS" ]; then echo "sim qsub FAILED"; exit 1; fi
JC=$(qsub -terse -N oodsc_$M -o logs/oodsc_$M.log -j y -hold_jid $JS <<JEOF
#!/bin/bash
#\$ -S /bin/bash
#\$ -cwd
source /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env-piff/bin/activate
python $B/scan_nans.py $N/$M/scalars.npz
RC=\$?
if [ \$RC -ne 0 ]; then
  { echo "To: sanaamz@mit.edu"; echo "Subject: [QG][NAN-GATE][sgs] $M FAILED the L018 scan -- postprocessing SKIPPED"; echo; echo "$N/$M"; } > $P/nangate_${M}_\$\$.mail
fi
exit \$RC
JEOF
)
JR=$(qsub -terse -N oodr_$M -o logs/oodr_$M.log -j y -q ibgpu.q -l gpu=1 -hold_jid $JC <<JEOF
#!/bin/bash
#\$ -S /bin/bash
#\$ -cwd
source /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env-piff/bin/activate
cd $B && python rerender_videos.py outputs/SGS_closure_ensemble_noreflection/$M --name DNS
JEOF
)
JB=$(qsub -terse -N oodb_$M -o logs/oodb_$M.log -j y -q ibgpu.q -l gpu=1 -hold_jid $JC,$JR <<JEOF
#!/bin/bash
#\$ -S /bin/bash
#\$ -cwd
source /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env-piff/bin/activate
cd $ML && python compute_pi_ff_gaussian_rebuild.py $N/$M --scales 4 8
RC=\$?
{ echo "To: sanaamz@mit.edu"; echo "Subject: [QG][LANDED][sgs] OOD member $M complete (sim+scan+render+build, rc=\$RC)"; echo; echo "$N/$M"; } > $P/ood_${M}_\$\$.mail
JEOF
)
echo "$M sim=$JS scan=$JC rr=$JR build=$JB"
