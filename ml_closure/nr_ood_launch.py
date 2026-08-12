"""nr_ood_launch.py -- GATED auto-launcher for the OOD coarse arms.

Sanaa/coordinator order 2026-08-07: the two mseas coarse arms -- LES (no
closure + Hou-Li) and SMAG (C_s 0.15 + Hou-Li), both on the ruled j32
convention -- must run on FPCape-const_short and FPSub-sail_6000 AS SOON
AS each member's refiltered product lands, and must NEVER run against a
partial or NaN-truncated one.  Extended 2026-08-11 to FPSq-chirp (the
square-prism/chirp OOD member) with the L025 completeness-stamp gate G2b
(manifest hash-verifies the product; see STAMPED_MEMBERS) and the dense
force cadence (FORCE_EVERY=500) the earlier arms only got via re-runs.

Run from cron every 15 min. It is cheap by construction: before the
product exists it exits in milliseconds; after the arms are submitted a
marker file makes it exit in milliseconds forever after. It submits each
member exactly once.

EVERY GATE MUST PASS OR NOTHING IS SUBMITTED. Each gate prints its
verdict and the numbers behind it, and the whole decision is written to
<member>/NR_OOD_LAUNCH.json next to the run dirs.

  G1 product present, and QUIESCENT (mtime > SETTLE_S ago) so a file
     still being written is never read.
  G2 product COMPLETE and FINITE: required keys; uniform, strictly
     increasing frame times; every omega_bar frame and both chi fields
     finite (L018 -- never build from NaN).
  G3 BC is the -lrs no-reflection configuration WITH the left absorbing
     strip (x_left > 0). A legacy -rtd member is a HARD STOP, reported,
     never submitted (Sanaa order: the left strip is what makes these
     builds "noreflection" -- 16x wall rms(omega), upstream large-scale
     power share 0.844 -> 0.001).
  G4 AB2 imaginary-axis stability gate on THE ARM's own grid/dt/nu:
         S = (5/12) (k_cut |U|max dt)^4 / (nu k_cut^2 dt)
     k_cut = sqrt(2)(2/3) k_max, k_max the PHYSICAL Nyquist (L019).
     |U|max is MEASURED (max |u_rot + U(t), v| over the valid population
     across the rollout window), not the inflow speed -- that is the
     convention the survey calibrated: it reproduces the quoted
     FPC-telS-A S = 0.26 and it correctly predicted the FPC-ramp fine
     twins dying at S = 2.08. S >= S_MAX refuses.
  G5 developed-flow floor from the member's OWN record, by the campaign
     criterion recorded in PATHS.md: the first frame whose valid-masked
     enstrophy reaches 0.8x its long-run median. Horizon P = the largest
     integer number of \\bar{T}_shed that fits the record from there;
     P < P_MIN refuses (Sanaa wants >= 20 periods).
  G6 idempotence: a marker file, so cron can never double-submit.

Population (L001): the rig valid mask, via the production
nr_common.valid_mask_from_chi (which asserts against
refilter_specg.build_valid_mask). \\bar{T}_shed is the shared
nr_common.mean_shed_period -- the SAME function both rigs use, so these
members are phased exactly like FPC-telS-A.

Usage:  python nr_ood_launch.py [--dry-run] [--member NAME]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nr_common import mean_shed_period, valid_mask_from_chi, load_inlet_table

ROOT = Path('/gdata/projects/ml_scope/Closure_modeling/QG-closure')
ENS = (ROOT / 'qg-simple-package-stable/src/qg/outputs/'
       'SGS_closure_ensemble_noreflection')
CODE = ROOT / 'qg-sgs-closure/ml_closure'
PRODUCT = 'DNS_LES_s8_specg_jac32_dl15.npz'
MEMBERS = ('FPCape-const_short', 'FPSub-sail_6000', 'FPSq-chirp')
SETTLE_S = 300.0          # product must be untouched this long (G1)
P_MIN = 20                # Sanaa: at least 20 shedding periods
S_MAX = 1.0               # AB2 imaginary-axis gate (G4)
# Velocity-convention discriminator tolerance (G4 pre-check), calibrated
# on the fleet 2026-08-12 (diag_ubar_convention, 6 members incl. all 3
# OOD): median per-frame |mean_xy(ubar)-U(t)|/U(t) is 7e-11..9e-11
# (max single frame 4.5e-10) when the convention is total, while the
# rotational statistic sits at 1.000. 1e-3 is ~7 orders above the
# measured residual and 3 orders below the wrong-convention value.
UBAR_TOL = 1.0e-3
CS = 0.15
MARKER = '.nr_ood_submitted'
L_DOM = 25.132741228718345
# Dense-cadence pattern of the OOD arms (d410a91 re-runs, cape-short /
# sail_6000 <arm>_dense: force_every_steps=500 in every forces.csv header;
# SAVE_EVERY is nr_ref_job.sh's default made explicit). At dt=1.25e-4 that
# is dt_rec=0.0625 t.u. -- 50-100+ samples per T_shed on every member,
# far above the 8/period gate that the field cadence aliased.
FORCE_EVERY = 500
SAVE_EVERY = 5000
# L025: members launched AFTER the stamp rule carry the completeness gate
# G2b (DATASET_MANIFEST.md hash-verifies the product). The two original
# OOD members predate per-member manifests on mseas and were launched and
# marked before this gate existed; their markers make them no-ops anyway.
STAMPED_MEMBERS = ('FPSq-chirp',)


def sha256_file(p, blocks=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for ch in iter(lambda: f.read(blocks), b''):
            h.update(ch)
    return h.hexdigest()


def log(msg):
    print('[ood-launch %s] %s' % (time.strftime('%Y-%m-%dT%H:%M:%S'), msg),
          flush=True)


def read_cfg(member):
    """BC block from the member's own config.yaml (G3)."""
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(member / 'config.yaml')
    bc = cfg.qg.bc
    return cfg, dict(
        function=str(OmegaConf.select(cfg, 'qg.bc.function', default='')),
        x_left=OmegaConf.select(cfg, 'qg.bc.x_left', default=None),
        width=OmegaConf.select(cfg, 'qg.bc.width', default=None),
        seam_width=OmegaConf.select(cfg, 'qg.bc.seam_width', default=None),
        sigma_max=OmegaConf.select(cfg, 'qg.bc.sigma_max', default=None),
        sponge=OmegaConf.select(cfg, 'qg.bc.sponge', default=None),
        inlet_velocity=OmegaConf.select(cfg, 'qg.bc.inlet_velocity',
                                        default=None)), bc


def s_number(N, umax, dt, nu, L=L_DOM):
    """AB2 imaginary-axis stability number. k_cut from the PHYSICAL
    Nyquist of THIS grid (L019: 2*pi*k_idx/L, never the bare index)."""
    k_max = 2.0 * np.pi * (N // 2) / L
    k_cut = np.sqrt(2.0) * (2.0 / 3.0) * k_max
    S = (5.0 / 12.0) * (k_cut * umax * dt) ** 4 / (nu * k_cut ** 2 * dt)
    return float(S), float(k_cut)


def evaluate(member):
    """Every gate. Returns (ok, record dict). Submits nothing."""
    rec = {'member': member.name, 'when': time.strftime('%Y-%m-%dT%H:%M:%S')}
    prod = member / PRODUCT

    # ---- G1 present and quiescent ------------------------------------- #
    if not prod.exists():
        rec.update(gate='G1', ok=False, why='product not present yet')
        return False, rec
    age = time.time() - prod.stat().st_mtime
    rec['product_mtime_age_s'] = round(age, 1)
    rec['product_bytes'] = prod.stat().st_size
    if age < SETTLE_S:
        rec.update(gate='G1', ok=False,
                   why='product written %.0fs ago (< %.0fs settle) -- may '
                       'still be growing' % (age, SETTLE_S))
        return False, rec

    # ---- G2 complete and finite --------------------------------------- #
    need = ('omega_bar', 'times', 'chi_obs_bar', 'chi_sponge_bar', 'ubar',
            'vbar', '_delta_les', '_scale')
    z = np.load(prod)
    missing = [k for k in need if k not in z.files]
    if missing:
        rec.update(gate='G2', ok=False, why='missing keys %s' % missing)
        return False, rec
    t = np.asarray(z['times'], dtype=np.float64).ravel()
    om = z['omega_bar'][0]
    if len(t) < 2 or len(t) != om.shape[0]:
        rec.update(gate='G2', ok=False,
                   why='times %d vs omega_bar frames %d' % (len(t),
                                                            om.shape[0]))
        return False, rec
    d = np.diff(t)
    if not (np.all(d > 0) and np.allclose(d, d[0], rtol=0, atol=1e-9)):
        rec.update(gate='G2', ok=False, why='frame cadence not uniform')
        return False, rec
    chi = np.squeeze(np.asarray(z['chi_obs_bar'], np.float64))
    chs = np.squeeze(np.asarray(z['chi_sponge_bar'], np.float64))
    bad = [i for i in range(om.shape[0])
           if not np.isfinite(np.asarray(om[i], np.float64)).all()]
    if bad or not (np.isfinite(chi).all() and np.isfinite(chs).all()):
        rec.update(gate='G2', ok=False,
                   why='NON-FINITE: %d omega_bar frames (first %s), chi ok=%s'
                       % (len(bad), bad[:3] if bad else None,
                          bool(np.isfinite(chi).all()
                               and np.isfinite(chs).all())))
        return False, rec
    rec.update(n_frames=int(len(t)), frame_dt=float(d[0]),
               t_first=float(t[0]), t_last=float(t[-1]),
               product_sha256=sha256_file(prod))

    # ---- G2b completeness STAMP (L025/L026) ---------------------------- #
    # A product file existing is NOT completeness (L025). The stamp is the
    # DATASET_MANIFEST.md the gated chain writes AFTER the refilter job
    # finishes, whose machine block records sha256(variant_payload) of the
    # finished product. Verification is by CONTENT (L008/L026): the hash
    # recomputed HERE from the file on disk (rec['product_sha256']) must
    # equal the stamped one -- two independently-produced operands. Missing
    # manifest = HOLD (the chain has not stamped yet -- never default to
    # pass, L026); hash mismatch = HARD STOP (the product changed after it
    # was stamped, a human must look).
    if member.name in STAMPED_MEMBERS:
        man = member / 'DATASET_MANIFEST.md'
        if not man.exists():
            rec.update(gate='G2b', ok=False,
                       why='L025 stamp not present yet (DATASET_MANIFEST.md '
                           'is written by the gated manifest job after the '
                           'refilter completes) -- holding, not defaulting')
            return False, rec
        txt = man.read_text()
        mark = '<!-- machine-block -->'
        try:
            block = txt.split(mark, 1)[1]
            block = block.split('```yaml', 1)[1].split('```', 1)[0]
            machine = yaml.safe_load(block)
            stamped = str(machine['sha256']['variant_payload'])
        except (IndexError, KeyError, yaml.YAMLError) as e:
            rec.update(gate='G2b', ok=False, stop=True,
                       why='DATASET_MANIFEST.md present but its machine '
                           'block / sha256.variant_payload is unreadable '
                           '(%r) -- refusing to treat an unparseable stamp '
                           'as complete (L026)' % e)
            return False, rec
        if stamped != rec['product_sha256']:
            rec.update(gate='G2b', ok=False, stop=True,
                       why='STAMP MISMATCH: manifest sha256.variant_payload '
                           '%s != product file sha256 %s -- the product '
                           'changed after it was stamped. HARD STOP.'
                       % (stamped[:16], rec['product_sha256'][:16]))
            return False, rec
        rec['stamp'] = dict(manifest=str(man.name),
                            variant_payload_sha256=stamped,
                            verified='recomputed-from-file == stamped (L008)')

    # ---- G3 sponge: -lrs WITH the left strip --------------------------- #
    cfg, bcd, _ = read_cfg(member)
    fn = bcd['function']
    xl = bcd['x_left']
    rec['bc'] = {k: (float(v) if isinstance(v, (int, float)) else v)
                 for k, v in bcd.items() if v is not None}
    if 'lrs' not in fn or xl is None or float(xl) <= 0:
        rec.update(gate='G3', ok=False, stop=True,
                   why='BC is %r with x_left=%r -- NOT the -lrs left-strip '
                       'no-reflection configuration. HARD STOP: refusing to '
                       'submit and refusing to guess.' % (fn, xl))
        return False, rec
    dx_l = float(xl) * L_DOM
    dx_r = float(bcd['width'] or 0) * L_DOM
    rec['sponge'] = dict(
        function=fn, left_support_frac=float(xl),
        left_support_len=dx_l, right_support_frac=float(bcd['width'] or 0),
        right_support_len=dx_r,
        seam_width_frac=float(bcd['seam_width'] or 0),
        top=None, bottom=None,
        note=('-lrs passes x_left and x_right=1-width and seam_width ONLY; '
              'y_top/y_bottom are never passed, so there is NO top and NO '
              'bottom side strip -- only the y-seam tent. Ramps are cubic '
              '(xi^3) and composed by MAX (no double-strength corners); '
              'application is Rayleigh, dw/dt += -ramp*w/eta_eff.'))

    # ---- geometry, unit, window --------------------------------------- #
    valid, xc, D = valid_mask_from_chi(chi, chs, L_DOM)
    t_tab, U_tab = load_inlet_table(member)
    from omegaconf import OmegaConf as _OC
    dt = nu = None
    for k in ('qg.time.dt', 'qg.integrator.dt', 'qg.solver.dt', 'qg.dt'):
        if _OC.select(cfg, k, default=None) is not None:
            dt = float(_OC.select(cfg, k))
            break
    for k in ('qg.pde.nu', 'qg.nu', 'qg.pde.viscosity'):
        if _OC.select(cfg, k, default=None) is not None:
            nu = float(_OC.select(cfg, k))
            break
    if dt is None or nu is None:
        rec.update(gate='G2', ok=False,
                   why='config has no dt (%r) or nu (%r) key I know'
                       % (dt, nu))
        return False, rec
    N_coarse = int(chi.shape[-1])
    rec.update(D=float(D), xc=float(xc), valid_px=int(valid.sum()),
               dt=dt, nu=nu, N_coarse=N_coarse,
               U_min=float(U_tab.min()), U_max_inflow=float(U_tab.max()),
               U_mean=float(U_tab.mean()),
               U_cov=float(U_tab.std() / U_tab.mean()))

    # ---- G5 developed-flow floor + horizon ----------------------------- #
    Zv = np.array([float((np.asarray(om[i], np.float64)[valid] ** 2).mean())
                   for i in range(len(t))])
    med = float(np.median(Zv[len(Zv) // 2:]))      # long-run = second half
    hit = np.flatnonzero(Zv >= 0.8 * med)
    if not len(hit):
        rec.update(gate='G5', ok=False,
                   why='no frame reaches 0.8x the long-run median enstrophy')
        return False, rec
    i0 = int(hit[0])
    t0 = float(t[i0])
    t_lim = float(t[-1])
    Tb = mean_shed_period(t_tab, U_tab, D, t0, t_lim)
    P = int(np.floor((t_lim - t0) / Tb))
    rec.update(Z_median_longrun=med, Z_at_floor=float(Zv[i0]),
               t_floor=t0, t_floor_frame=i0, T_bar_shed=float(Tb),
               periods=P, t_end=float(t0 + P * Tb),
               margin_to_record=float(t_lim - (t0 + P * Tb)),
               n_steps=int(round(P * Tb / dt)),
               floor_rule=('first frame with valid-masked enstrophy >= 0.8x '
                           'its long-run median (PATHS.md campaign '
                           'criterion), applied to this member\'s OWN record'))
    if P < P_MIN:
        rec.update(gate='G5', ok=False,
                   why='record supports only P=%d periods of Tbar=%.4f from '
                       't=%.3f (< P_MIN=%d)' % (P, Tb, t0, P_MIN))
        return False, rec

    # ---- G4 stability, on the ARM's grid, with a MEASURED |U|max ------- #
    ub, vb = z['ubar'][0], z['vbar'][0]
    Us = np.asarray(z['U_snap']).ravel() if 'U_snap' in z.files else None

    # --- velocity convention: TOTAL or ROTATIONAL? (frame-by-frame) ----- #
    # The product's `ubar` is the TOTAL velocity -- the free stream is
    # ALREADY in it. Adding Ui on top double-counts it: that reported
    # |U|max = 7.829 on the COARSE field where the FINE field measures
    # 6.634, and a filtered field cannot exceed its source.
    # Rotational-vs-total is a REPEAT class (CONVENTIONS 3's `+1`), so per
    # universal invariant 4 it carries a runtime check, not a comment.
    #
    # The check is FRAME-BY-FRAME, not window-mean (fixed 2026-08-12):
    # the original window-mean test compared a subsampled window mean of
    # ubar against the FULL-TABLE mean of U and broke on the swept-sine
    # member FPSq-chirp (2.19648 vs 2.01151 -- two different averaging
    # windows of a modulated U agree only for const members). Verified on
    # the fleet (diag_ubar_convention, 2026-08-12, 6 members): the k=0
    # mode of the rotational part is zero on the periodic domain and the
    # filter preserves k=0, so under the total convention each frame's
    # planar mean equals U(t_frame) to ~1e-10 -- per-frame residuals are
    # sharp where window means are blunt. U at each frame comes from the
    # SAME source the umax loop uses: U_snap when the product carries it,
    # else the member's own inlet table via load_inlet_table + np.interp,
    # the rig's stated linear-in-t convention (L004 -- no new convention).
    _n = len(t)
    _um = np.array([float(np.asarray(ub[i], np.float64).mean())
                    for i in range(i0, _n)])
    _Ui = (np.asarray(Us, np.float64).ravel()[i0:_n] if Us is not None
           else np.interp(t[i0:_n], t_tab, U_tab))
    assert np.isfinite(_Ui).all() and np.all(np.abs(_Ui) > 0), (   # L016
        'U(t) at analysis-window frames is non-finite or zero -- cannot '
        'form relative residuals')
    _e_tot = float(np.median(np.abs(_um - _Ui) / np.abs(_Ui)))
    _e_rot = float(np.median(np.abs(_um) / np.abs(_Ui)))
    _is_total = _e_tot < UBAR_TOL
    _is_rot = _e_rot < UBAR_TOL
    assert _is_total or _is_rot, (
        'ubar planar mean tracks NEITHER convention frame-by-frame over '
        'the analysis window: median |mean_xy(ubar)-U(t)|/U(t) = %.3e '
        '(total), median |mean_xy(ubar)|/U(t) = %.3e (rotational), '
        'tol %.1e; refusing to guess whether to add the free stream'
        % (_e_tot, _e_rot, UBAR_TOL))
    assert not (_is_total and _is_rot), (
        'ubar planar mean matches BOTH conventions (medians %.3e / %.3e '
        '< tol %.1e) -- degenerate U(t)~0 record, refusing to guess'
        % (_e_tot, _e_rot, UBAR_TOL))

    umax = 0.0
    for i in range(i0, len(t)):
        u = np.asarray(ub[i], np.float64)
        v = np.asarray(vb[i], np.float64)
        Ui = (float(Us[i]) if Us is not None
              else float(np.interp(t[i], t_tab, U_tab)))
        sp = (np.sqrt(u ** 2 + v ** 2) if _is_total
              else np.sqrt((u + Ui) ** 2 + v ** 2))
        umax = max(umax, float(sp[valid].max()))
    S, k_cut = s_number(N_coarse, umax, dt, nu)
    S_in, _ = s_number(N_coarse, float(U_tab.max()), dt, nu)
    rec.update(U_max_measured=umax, k_cut_coarse=k_cut,
               S_coarse_measured=S, S_coarse_inflow=S_in,
               S_margin=float(S_MAX / S) if S > 0 else None,
               ubar_convention=('total' if _is_total else 'rotational'),
               ubar_frame_med_rel_total=_e_tot,
               ubar_frame_med_rel_rot=_e_rot,
               ubar_tol=UBAR_TOL,
               S_note=('|U|max measured over the rollout window on the '
                       'valid population (the survey-calibrated '
                       'convention); coarse 256^2 grid, member dt and nu; '
                       'ubar treated as %s velocity (frame-by-frame '
                       'median rel residual: total %.3e, rotational %.3e, '
                       'tol %.1e)'
                       % ('TOTAL -- free stream NOT re-added' if _is_total
                          else 'ROTATIONAL -- free stream added',
                          _e_tot, _e_rot, UBAR_TOL)))
    if not np.isfinite(S) or S >= S_MAX:                    # L016 finiteness
        rec.update(gate='G4', ok=False,
                   why='S=%.4g >= %.2f -- AB2 imaginary-axis unstable, '
                       'refusing' % (S, S_MAX))
        return False, rec

    rec.update(gate='ALL', ok=True, why='all gates passed')
    return True, rec


def submit(member, rec, dry):
    P = rec['periods']
    t0 = rec['t_floor']
    # L017: the submission record carries byte-hashes of every payload the
    # arms will execute, taken at submit time from the deployed tree.
    rec['payload_sha256'] = {
        p: sha256_file(CODE / p) for p in
        ('nr_ref_job.sh', 'nr_ref_run.py', 'nr_common.py', 'jacobian32.py',
         'metrics.py', 'refilter_specg.py', 'smagorinsky.py', 'houli.py',
         'nr_force_acc.py')}
    jobs = []
    for name, extra, out in (
            ('LES', [], 'NR_ref_none_houli_%dp' % P),
            ('SMAG', ['ARM=smag', 'CS=%g' % CS],
             'NR_ref_smag_cs%.2f_houli_%dp' % (CS, P))):
        v = ['MEMBER=%s' % member.name, 'PERIODS=%d' % P,
             'TFLOOR=%.6f' % t0, 'TSTART=%.6f' % t0,
             'OUT=%s' % out, 'NR_HOULI=1', 'NR_TSHED_MEAN=1',
             'SAVE_EVERY=%d' % SAVE_EVERY,
             'FORCE_EVERY=%d' % FORCE_EVERY] + extra
        cmd = ['qsub', '-q', 'ibgpu.q', '-l', 'gpu=1',
               '-N', 'ood%s' % name[:5], '-v', ','.join(v), 'nr_ref_job.sh']
        if dry:
            log('DRY-RUN would submit: %s' % ' '.join(cmd))
            jobs.append(dict(arm=name, out=out, cmd=' '.join(cmd),
                             job_id='dry-run'))
            continue
        r = subprocess.run(cmd, cwd=str(CODE), capture_output=True, text=True)
        log('%s -> rc=%d %s' % (name, r.returncode, r.stdout.strip()
                                or r.stderr.strip()))
        if r.returncode != 0:
            raise SystemExit('qsub failed for %s: %s' % (name, r.stderr))
        jid = ''.join(c for c in r.stdout.split('("')[0] if c.isdigit())
        jobs.append(dict(arm=name, out=out, cmd=' '.join(cmd), job_id=jid))
    rec['jobs'] = jobs
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--member', default=None)
    a = ap.parse_args()
    names = (a.member,) if a.member else MEMBERS
    for nm in names:
        member = ENS / nm
        if not member.is_dir():
            log('%s: member dir absent' % nm)
            continue
        if (member / MARKER).exists() and not a.dry_run:
            continue                       # already launched; silent no-op
        ok, rec = evaluate(member)
        if not ok:
            log('%s: HOLD at %s -- %s' % (nm, rec.get('gate'), rec['why']))
            if rec.get('stop'):
                (member / 'NR_OOD_LAUNCH_STOP.json').write_text(
                    json.dumps(rec, indent=1))
                log('%s: *** HARD STOP written to NR_OOD_LAUNCH_STOP.json '
                    '-- needs a human ruling ***' % nm)
            continue
        log('%s: ALL GATES PASS -- Tbar=%.6f P=%d t0=%.3f t_end=%.3f '
            'S_coarse=%.4g (margin %.0fx) sponge=%s'
            % (nm, rec['T_bar_shed'], rec['periods'], rec['t_floor'],
               rec['t_end'], rec['S_coarse_measured'], rec['S_margin'],
               rec['sponge']['function']))
        submit(member, rec, a.dry_run)
        if not a.dry_run:
            (member / 'NR_OOD_LAUNCH.json').write_text(
                json.dumps(rec, indent=1))
            (member / MARKER).write_text(rec['when'] + '\n')
        else:
            log('DRY-RUN record: ' + json.dumps(
                {k: rec[k] for k in ('T_bar_shed', 'periods', 't_floor',
                                     't_end', 'margin_to_record', 'n_steps',
                                     'S_coarse_measured', 'S_coarse_inflow',
                                     'U_max_measured', 'k_cut_coarse',
                                     'Z_at_floor', 'Z_median_longrun',
                                     'valid_px', 'D', 'dt', 'nu')}))


if __name__ == '__main__':
    main()
