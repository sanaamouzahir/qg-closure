"""nr_sq_preflight.py -- gate + arithmetic for the FPSq-chirp ORCD lockstep
(sgs_brink perfect-closure arm, staged 2026-08-11 while mseas 1852404 runs).

Runs ON mseas inside nr_sq_stage_job.sh, AFTER the newcase chain's manifest
job (1852409) has left the queue.  It decides, loudly, whether the chain
actually SUCCEEDED (L025/L026: job-gone is not success -- every gate body in
launch_fpsq_chirp.sh exits 0 on a dirty NaN scan, so the artifacts are the
only truth), and computes the lockstep submission arithmetic with the SAME
helpers the rig itself uses (nr_common.mean_shed_period,
valid_mask_from_chi -- one definition, both hosts, L009).

PASS -> writes  <member>/LOCKSTEP_STAGE_OK.json   (full record, shas)
        and     <member>/LOCKSTEP_STAGE.env       (bash-sourceable values)
FAIL -> writes  <member>/LOCKSTEP_STAGE_FAIL.txt  and exits 3.  Never trims
        the horizon silently: an over-budget horizon is a FAILURE with the
        max feasible PERIODS stated, for a human to ratify.

FLOOR + HORIZON == THE COARSE ARMS' (commit 8104716 coordination): the
mseas LES/SMAG reference arms are auto-launched by nr_ood_launch.py with
G5's developed-flow floor (first product frame whose valid-masked
enstrophy reaches 0.8x its long-run median, long-run = second half) and
P = floor((t_record_end - t_floor)/Tbar).  The lockstep replicates that
arithmetic OPERAND FOR OPERAND (same product frames, same
valid_mask_from_chi, same mean_shed_period) so all three arms share one
window, exactly as telS-A (44.55) and cape-short (10.35) did; if
NR_OOD_LAUNCH.json already exists, equality with it is ASSERTED.
Wall model: ORCD mit_normal_gpu L40S, measured 0.018112 s/step
  (FPC-telS-A 585,611 steps, meta timers) + startup/flush overhead.

NOTE (flag for Sanaa): T_shed is the charter UNIT D/(0.21*U) -- the St=0.21
cylinder convention shared by every rig via nr_common.mean_shed_period.  A
physical square-prism Strouhal is ~0.13; the unit is kept ONE definition
everywhere, it is not a physical shedding-period claim for the square.

Usage: python nr_sq_preflight.py <member_dir> [--product DNS_LES_s8_specg_jac32_dl15.npz]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nr_common import (load_inlet_table, mean_shed_period, sha256_file,
                       valid_mask_from_chi)

PER_MIN = 20              # nr_ood_launch.P_MIN -- Sanaa: >= 20 periods
SEC_PER_STEP = 0.018112   # L40S measured total (fine+filter+closure+coarse+diag)
WALL_OVERHEAD_S = 1500.0  # startup (solver builds, cuda init) + flushes
WALL_BUDGET_S = 19800.0   # 5.5 h of the 6 h mit_normal_gpu cap
STEP_HARD_CAP = 1_050_000


def fail(member, msg):
    txt = (f"LOCKSTEP STAGE FAIL {time.strftime('%Y-%m-%dT%H:%M:%S')}\n"
           f"{msg}\nNO ORCD SUBMISSION WILL FIRE. Human decision required.\n")
    (member / 'LOCKSTEP_STAGE_FAIL.txt').write_text(txt)
    print(txt, file=sys.stderr)
    sys.exit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('member')
    ap.add_argument('--product', default='DNS_LES_s8_specg_jac32_dl15.npz')
    args = ap.parse_args()
    m = Path(args.member)

    # ---- GATE 1: the L018 scan verdict (chain gates exit 0 on dirty scans,
    # so this file is the completion authority, not queue state)
    ns = m / 'NAN_STATUS.txt'
    if not ns.exists():
        fail(m, 'NAN_STATUS.txt missing -- post-sim scan never ran')
    ns_txt = ns.read_text()
    if 'exit 0' not in ns_txt:
        fail(m, f'NAN_STATUS.txt is not clean:\n{ns_txt[-2000:]}')

    # ---- GATE 2: product + manifest exist (the manifest is written only by
    # a nr_make_manifest.py run that passed its geometry certification, so
    # its presence IS the chain's end-of-run stamp -- L025)
    prod = m / args.product
    if not prod.exists():
        fail(m, f'product {args.product} missing -- refilter never landed')
    if not (m / 'DATASET_MANIFEST.md').exists():
        fail(m, 'DATASET_MANIFEST.md missing -- manifest job did not certify')
    if not (m / 'DNS_FR.npz').exists():
        fail(m, 'DNS_FR.npz missing -- no fine record to extract the IC from')

    # ---- GATE 3: product content sane + finite (L018 cheap spot check)
    z = np.load(prod)
    for k in ('omega_bar', 'times', 'chi_obs_bar', 'chi_sponge_bar'):
        if k not in z.files:
            fail(m, f'product lacks key {k} (keys: {z.files})')
    times = np.asarray(z['times'], np.float64).reshape(-1)
    chi = np.squeeze(np.asarray(z['chi_obs_bar'], np.float64))
    chi_sp = np.squeeze(np.asarray(z['chi_sponge_bar'], np.float64))
    # omega_bar is stored (1, T, N, N): strip the leading singleton MEMBER
    # axis exactly as nr_ood_launch does (om = z['omega_bar'][0]). The
    # pre-fix code indexed the un-stripped array: [0] and [-1] were both
    # the WHOLE (T,N,N) stack (so "first/last frame" checked the stack
    # twice), and the G5 loop's om[i][valid] crashed with a boolean-index
    # mismatch (T=266 vs N=256) -- job 1852611, 2026-08-12.
    om = z['omega_bar'][0]
    if om.shape[0] != len(times):
        fail(m, f'omega_bar frames {om.shape[0]} != times {len(times)}')
    om0 = np.asarray(om[0], np.float64)
    om1 = np.asarray(om[-1], np.float64)
    if not (np.isfinite(om0).all() and np.isfinite(om1).all()):
        fail(m, 'product omega_bar first/last frame carries non-finite values')
    if not np.isfinite(times).all():
        fail(m, 'product times non-finite')
    script_sha = str(z['_script_sha256']) if '_script_sha256' in z.files else 'absent'

    # ---- geometry via the rig's own helper (asserts == production mask)
    valid, xc, D = valid_mask_from_chi(chi, chi_sp, 8.0 * np.pi)

    # ---- dt from the member config (rule 4: explicit float cast)
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(m / 'config.yaml')
    dt = float(cfg.qg.time.dt)

    # ---- developed-flow floor: nr_ood_launch G5, replicated operand for
    # operand (Zv over the SAME valid mask on the SAME product frames;
    # long-run median = second half; first frame >= 0.8x) so the lockstep
    # shares the coarse arms' window exactly
    Zv = np.array([float((np.asarray(om[i], np.float64)[valid] ** 2).mean())
                   for i in range(len(times))])
    med = float(np.median(Zv[len(Zv) // 2:]))
    hit = np.flatnonzero(Zv >= 0.8 * med)
    if not len(hit):
        fail(m, 'G5: no frame reaches 0.8x the long-run median enstrophy')
    i_floor = int(hit[0])
    t_start = float(times[i_floor])

    # fine IC frame: the DNS_FR frame at the SAME time (same 0.45 cadence;
    # tolerance asserted, L024)
    zfr = np.load(m / 'DNS_FR.npz')
    t_fr = np.asarray(zfr['times'], np.float64).reshape(-1)
    i0 = int(np.argmin(np.abs(t_fr - t_start)))
    if abs(float(t_fr[i0]) - t_start) > 1e-6:
        fail(m, f'fine record has no frame at the G5 floor t={t_start} '
                f'(nearest {t_fr[i0]}) -- cadences diverged')
    ic_name = 'fine_ic_t' + ('%.2f' % t_start).replace('.', 'p') + '.npz'

    # ---- horizon arithmetic, ONE definition (nr_common.mean_shed_period)
    t_tab, U_tab = load_inlet_table(m)
    t_end_rec = float(times[-1])
    Tbar = mean_shed_period(t_tab, U_tab, D, t_start, t_end_rec)
    per_record = (t_end_rec - t_start) / Tbar
    periods = int(np.floor(per_record))
    if periods < PER_MIN:
        fail(m, f'only {per_record:.2f} periods fit the record '
                f'[{t_start:.3f}, {t_end_rec:.3f}] at Tbar={Tbar:.4f} -- '
                f'below P_MIN={PER_MIN} (nr_ood_launch would refuse too)')

    # ---- cross-check against the coarse-arm launcher, if it fired first
    ool = m / 'NR_OOD_LAUNCH.json'
    if ool.exists():
        try:
            orec = json.loads(ool.read_text())
        except ValueError:
            orec = {}
        o_t0 = orec.get('t_floor')
        o_P = orec.get('periods')
        if o_t0 is not None and abs(float(o_t0) - t_start) > 1e-9:
            fail(m, f'G5 floor {t_start} != coarse-arm launcher t_floor '
                    f'{o_t0} -- the arms would not share a window (L003: '
                    f'reconcile before anything runs)')
        if o_P is not None and int(o_P) != periods:
            fail(m, f'horizon P={periods} != coarse-arm launcher periods '
                    f'{o_P} -- reconcile before anything runs')
    n_steps = int(round(periods * Tbar / dt))
    wall_est = n_steps * SEC_PER_STEP + WALL_OVERHEAD_S
    if n_steps > STEP_HARD_CAP or wall_est > WALL_BUDGET_S:
        per_max = int(np.floor((WALL_BUDGET_S - WALL_OVERHEAD_S)
                               / SEC_PER_STEP * dt / Tbar))
        fail(m, f'HORIZON OVER BUDGET: {periods}P = {n_steps} steps, est '
                f'{wall_est/3600:.2f} h > {WALL_BUDGET_S/3600:.2f} h budget '
                f'(6 h cap, no resume in nr_perfect_run.py). Max feasible = '
                f'{per_max}P. NOT trimming silently -- Sanaa decides: trim, '
                f'or run on mseas per the 2026-08-09 ruling.')

    rec = dict(
        member=str(m), product=args.product, stamped=time.strftime('%FT%T'),
        gates=dict(nan_status='exit 0', manifest=True,
                   product_script_sha256=script_sha),
        geometry=dict(D=float(D), xc=float(xc),
                      valid_px=int(valid.sum())),
        dt=dt, t_start=t_start, ic_frame=i0, ic_name=ic_name,
        t_record_end=t_end_rec, Tbar_shed=float(Tbar),
        Tbar_window=[t_start, t_end_rec],
        g5=dict(t_floor=t_start, t_floor_frame=i_floor,
                Z_at_floor=float(Zv[i_floor]), Z_median_longrun=med,
                floor_rule='first frame with valid-masked enstrophy >= '
                           '0.8x its long-run (second-half) median -- '
                           'nr_ood_launch G5, replicated so the ORCD '
                           'lockstep shares the mseas coarse arms\' window'),
        Tshed_note='charter unit D/(0.21 U), nr_common.mean_shed_period -- '
                   'NOT a physical square-prism Strouhal claim',
        periods=int(periods), periods_record_max=float(per_record),
        n_steps_est=n_steps,
        wall_model=dict(sec_per_step=SEC_PER_STEP,
                        overhead_s=WALL_OVERHEAD_S,
                        est_s=float(wall_est), budget_s=WALL_BUDGET_S),
        out_dir=f'NR_SGSBRINK_{periods}P',
        sha256=dict(product=sha256_file(prod),
                    config=sha256_file(m / 'config.yaml'),
                    U_of_t=sha256_file(m / 'U_of_t.npz')),
    )
    (m / 'LOCKSTEP_STAGE_OK.json').write_text(json.dumps(rec, indent=1))
    (m / 'LOCKSTEP_STAGE.env').write_text(
        f"T_START={t_start}\nIC_NAME={ic_name}\nPER={periods}\n"
        f"NR_OUT=NR_SGSBRINK_{periods}P\nN_STEPS_EST={n_steps}\n")
    print(f'[preflight] PASS: t_start={t_start} Tbar={Tbar:.4f} '
          f'PER={periods} (record max {per_record:.2f}) steps={n_steps} '
          f'est {wall_est/3600:.2f} h / 6 h cap; D={D:.4f} xc={xc:.3f}; '
          f'ic={ic_name}')


if __name__ == '__main__':
    main()
