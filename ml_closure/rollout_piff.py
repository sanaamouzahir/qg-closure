"""
ORDER R (Sanaa 2026-07-28) — a-posteriori rollout runner, SPATIAL closure only.

Arms (R3): none | true_closure (R2 truth-injection ceiling, Brener protocol)
| nn_closure. Same IC, same length; the runner does ONE (member, arm, IC) —
the submit script fans out. R2 gate: true_closure must track filtered DNS
visibly longer than none from the same IC before any nn arm is read.

Solver construction: the member run dir's saved config.yaml (the exact
production scenario — obstacle mask, penalty, sponge, inflow schedule) with
the grid overridden to the coarse resolution (default 256, = training scale).
dt kept from the config unless --dt (FLAGGED: coarse-grid dt retuning is a
Sanaa decision, not an agent one).

Coupling: operator.source is WRAPPED — closure term added AFTER the solver's
dealiased patch sum (R0 dealias bypass) and INSIDE the function the AB2 cache
consumes (rides the 1.5/-0.5 explicit group). manifest: dealias_bypass=true.

IC: filtered-DNS omega at the stored frame nearest --t0 (default 100.0, val
window), state.t set to that frame's exact time.

NaN policy (never-again rule): 2 consecutive non-finite steps -> save last
finite state, NAN_ABORT.txt, exit 9.

Outputs under --outdir (reports convention I23):
  progress.csv   per step: t, budget scalars, wall_ms; per matched frame:
                 traj rel-L2, correlation
  fields.npy     omega_bar at stored-frame cadence (arms comparable)
  spectra.npz    radial energy+enstrophy spectra every --spec-every frames
  status.md      <=20-line digest, rewritten as the run progresses
  summary.md     final: decorrelation times (0.95/0.5), stability ledger,
                 R5 timing table
  manifest.json  ckpt, chain, H2 gate, sigma provenance, dt, IC, deviations
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def radial_spectra(om, Ny, Nx, mask=None, L_dom=None):
    """Radial energy + enstrophy spectra of a physical omega field (H,W).

    population: mask REQUIRED (L001), valid-indicator m^2=m convention;
    the field is valid-ZEROED before the transform (L013), so what is
    reported is the band content of the WINDOWED field.

    TWO DEFECTS FIXED 2026-08-07 (both were flagged in metrics.py's L009
    "producers to keep in sync" note on 2026-08-05 and left unfixed):

      L019  E(k) was Z/k^2 with k the bare MODE INDEX. On L = 8*pi the
            physical wavenumber is k_idx/4, so the index form understates
            E(k) by (L/2pi)^2 = 16 at every shell. Z(k) was unaffected.
            `L_dom` is now required for E and comes from the run's grid.
      shell binning used km.astype(int64), i.e. FLOOR, while every other
            spectrum in this project (metrics.shell_index_fft2, the
            tandem accumulators, pp_data) uses rint. Floor shifts power
            half a shell downward and made these curves non-overlayable
            with the rig's own.

    Both are now delegated to ml_closure/metrics.py so there is one
    implementation (L009). ARTIFACTS AFFECTED: any spectra.npz written by
    a previous ORDER-R rollout carries the old Ek (16x low, floor-binned);
    those files are not regenerated here -- see
    docs/CONVENTION_SWEEP_2026-08-07.md."""
    if mask is None:
        raise ValueError('[L001] radial_spectra needs an explicit mask= '
                         'population (pass rd.valid)')
    if L_dom is None:
        raise ValueError('[L019] radial_spectra needs L_dom (the solver '
                         'grid.Lx) to build E(k) = Z(k)/k_phys^2; the bare '
                         'mode index is a factor (L/2pi)^2 = 16 wrong at '
                         'L = 8*pi.')
    import metrics as _M
    sh, nsh = _M.shell_index_np(Ny, Nx)
    # population: masked, valid-zeroed before the transform (L001/L013)
    Zk = _M.masked_spectrum(np.asarray(om, dtype=np.float64) / (Ny * Nx),
                            mask=mask, shell=sh, nsh=nsh)
    Ek = _M.energy_from_enstrophy(Zk, _M.k_phys_shell(nsh, L_dom))
    return Ek, Zk


def main():
    ap = argparse.ArgumentParser(description="ORDER R a-posteriori rollout "
                                             "(spatial closure)")
    ap.add_argument('--run-dir', required=True,
                    help='member sim dir (holds config.yaml + stored fields)')
    ap.add_argument('--mode', required=True,
                    choices=['none', 'true_closure', 'nn_closure'])
    ap.add_argument('--ckpt', default=None,
                    help='CNN ckpt (required for nn_closure AND true_closure '
                         '— its conf defines the target variant + planes)')
    ap.add_argument('--chain', default='ylp75+iso+lowk')
    ap.add_argument('--lowk-k1', type=float, default=6.0)
    ap.add_argument('--lowk-k2', type=float, default=12.0)
    ap.add_argument('--t0', type=float, default=100.0,
                    help='IC time (nearest stored frame; val window default)')
    ap.add_argument('--t-end', type=float, default=120.0)
    ap.add_argument('--coarse-n', type=int, default=512,
                    help='coarse solver grid; 512 = the production scale-4 '
                         'coarse of the 2048^2 DNS (default was 256 pre-'
                         '2026-08-01 -- the R2 first-fire guard caught it)')
    ap.add_argument('--dt', type=float, default=None,
                    help='override config dt (FLAG to Sanaa before using)')
    ap.add_argument('--spec-every', type=int, default=8,
                    help='spectra cadence in stored-frame hits')
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--device',
                    default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--profile-steps', type=int, default=50,
                    help='first N steps individually timed (R5)')
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- solver from the member's saved production config ---------------- #
    from omegaconf import OmegaConf
    cfgp = Path(args.run_dir) / 'config.yaml'
    if not cfgp.exists():
        sys.exit(f"{cfgp} missing — cannot reconstruct the scenario")
    cfg = OmegaConf.load(cfgp)
    cfg.qg.grid.Nx = args.coarse_n
    cfg.qg.grid.Ny = args.coarse_n
    # The saved production config points bc.inlet_table at the ORIGINAL
    # build-time table (outputs/.../tables/<sig>.npz), which no longer
    # exists on disk. Every member ships the SAME schedule as U_of_t.npz in
    # its own run dir (manifest files.u_table) -- repoint there, and fail
    # loudly if neither is present (2026-08-01 R2 first-fire fix; the
    # rollout must never silently fall back to a constant inlet).
    try:
        tbl = cfg.qg.bc.get('inlet_table', None)
    except Exception:
        tbl = None
    if tbl is not None:
        local_tbl = Path(args.run_dir) / 'U_of_t.npz'
        if not Path(str(tbl)).exists():
            if not local_tbl.exists():
                sys.exit(f"inlet_table {tbl} missing and no {local_tbl} "
                         f"fallback -- refusing (inlet schedule is "
                         f"load-bearing for the modulated members)")
            cfg.qg.bc.inlet_table = str(local_tbl)
            print(f"[rollout] inlet_table repointed to {local_tbl} "
                  f"(build-time table absent)", flush=True)
    if args.dt is not None:
        cfg.qg.time.dt = float(args.dt)
    from qg.solver.qg import QG
    from qg.solver.opt.basis import to_physical, to_spectral
    # HARD GUARD (closure-reviewer M5): with split_bc the AB2 cache is
    # shared between split_source and source — the wrapped closure would be
    # extrapolated against the WRONG history. Refuse.
    try:
        if bool(cfg.qg.integrator.split_bc):
            sys.exit("config has integrator.split_bc=true — the shared AB "
                     "cache corrupts the closure's 1.5/-0.5 extrapolation; "
                     "rollout refuses (set split_bc=false)")
    except AttributeError:
        pass
    solver = QG(cfg.qg)
    dt = float(solver.dt)
    # grid.device is a STRING on this solver build ('cuda:0'); the profiling
    # branches below want a torch.device. Normalize once (2026-08-01 R2
    # first-fire fix -- was AttributeError: 'str' has no attribute 'type').
    dev = solver.grid.device
    if not isinstance(dev, torch.device):
        dev = torch.device(str(dev))

    # ---- closure forcing + source wrap ----------------------------------- #
    sys.path.insert(0, str(HERE))
    from closure_forcing import ClosureForcing
    forcing = None
    if args.mode != 'none':
        if args.ckpt is None:
            sys.exit("--ckpt required for closure arms (conf/planes/variant)")
        forcing = ClosureForcing(
            args.mode, args.run_dir, ckpt_path=args.ckpt, device=str(dev),
            chain=args.chain, lowk_k1=args.lowk_k1, lowk_k2=args.lowk_k2,
            to_physical=to_physical, to_spectral=to_spectral)
        orig_source = solver.operator.source
        def wrapped_source(state):
            return orig_source(state) + forcing(state)      # post-dealias
        solver.operator.source = wrapped_source
    r = forcing.r if forcing is not None else None
    if r is None:
        # arm 'none' still needs the stored fields for IC + trajectory error;
        # reuse RunData with the ckpt conf (required arg even for none)
        if args.ckpt is None:
            sys.exit("--ckpt required (RunData conf for IC/metrics)")
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        # same corrected-target override as ClosureForcing (Sanaa 2026-07-30)
        # so the none-arm's trajectory metrics read the same Pi' convention
        ck['conf'].setdefault('data', {})['dealias_correct_pi'] = True
        from dataset_piff import RunData
        r = RunData(args.run_dir, ck['conf'])

    if (r.Ny, r.Nx) != (args.coarse_n, args.coarse_n):
        sys.exit(f"stored coarse fields are {r.Ny}x{r.Nx} but --coarse-n="
                 f"{args.coarse_n} — grids must match for IC + metrics")
    # domain-length consistency (reviewer note 11): RunData dx comes from the
    # DATASET manifest, the solver's from config.yaml — they must agree or
    # every physical scale (sdf, D, stations) silently mismatches
    Lx_solver = float(solver.grid.Lx)
    Lx_data = float(r.Nx * r.dx)
    if abs(Lx_solver - Lx_data) > 1e-8 * max(Lx_solver, 1.0):
        sys.exit(f"domain length mismatch: solver Lx={Lx_solver} vs "
                 f"dataset Nx*dx={Lx_data}")
    valid_t = torch.from_numpy(r.valid).to(dev)
    # ORDER F: per-step body integrals INT chi*u dA (term1 numerator; term2
    # = its d/dt, both assembled post-hoc by force_extraction.py). chi = the
    # member's filtered obstacle weight — same body definition as the fDNS
    # extraction, one code path (F4).
    chi_t = torch.from_numpy(r.chi_obs.astype(np.float64)).to(dev)
    dA = float(r.dx * r.dy)
    # metrics support = r.valid (closure-reviewer HIGH F1): body interior,
    # sponge and the upstream reflection strip are excluded from the
    # trajectory error and correlation — same support as rollout_metrics,
    # so the R2 verdict and the post-hoc analysis read the same number

    # ---- IC: filtered-DNS state at nearest stored frame to t0 ------------ #
    fi0 = int(np.argmin(np.abs(r.times - args.t0)))
    om0 = torch.from_numpy(r.omega[fi0].astype(np.float64)) \
        .to(dev, torch.float64)[None]                       # (1,H,W)
    # state via solver.init() then override — the _state signature differs
    # between solver generations; init() is stable across both
    state = solver.init()
    state.qh = to_spectral(om0).to(state.qh.dtype)
    state.t = float(r.times[fi0])
    # review F3: the 0.2.1-era _state has NO lazy-sync setter — without an
    # explicit resync the FIRST step's Jacobian and closure would read
    # u/v/psi of the config IC, not om0. Harmless no-op on the new
    # generation (its setter already invalidated).
    if hasattr(state, 'update_uv'):
        state.update_uv()
    # review F5 (sweep-2 hardening: MIN not median — the loader explicitly
    # disclaims uniform frame times, and one locally dense pair is enough to
    # skew the match permanently): a step must never jump past two frame
    # times within the rollout window.
    tw = r.times[r.times >= r.times[fi0]]
    fsp = float(np.min(np.diff(tw))) if tw.size > 1 else float('inf')
    if dt > 0.5 * fsp:
        sys.exit(f"dt={dt:.3e} > half the MINIMUM stored-frame spacing in "
                 f"the rollout window ({fsp:.3e}) — frame matching would "
                 f"skew; reduce dt or accept explicitly with a code change")
    print(f"[rollout] IC = stored frame {fi0} (t={state.t:.4f}); "
          f"arm={args.mode}; dt={dt:.3e}; horizon t_end={args.t_end}")

    manifest = {'order': 'R', 'arm': args.mode, 'member': r.name,
                'run_dir': str(args.run_dir), 'ckpt': str(args.ckpt),
                'coarse_n': args.coarse_n, 'dt': dt,
                'dt_overridden': args.dt is not None,
                'ic_frame': fi0, 'ic_t': state.t, 't_end': args.t_end,
                'deviations': ['D1 source-wrapper (not fc_library)',
                               'D2 valid-masked forcing',
                               'D3 true mode: no extra chain']}
    if forcing is not None:
        manifest.update(forcing.manifest())
    with open(outdir / 'manifest.json', 'w') as f:
        json.dump(manifest, f, indent=1)

    # ---- run loop -------------------------------------------------------- #
    steps = int(np.ceil((args.t_end - state.t) / dt))
    frame_times = r.times
    next_frame = fi0 + 1
    fields, ftimes = [om0[0].cpu().numpy().astype(np.float32)], [state.t]
    spectra = {'t': [], 'Ek': [], 'Zk': []}
    # L_dom from the SOLVER GRID, checked equal to the dataset's Nx*dx
    # above -- never a literal (L019 enforcement clause).
    Ek0, Zk0 = radial_spectra(r.omega[fi0].astype(np.float64), r.Ny, r.Nx,
                              mask=r.valid, L_dom=Lx_solver)
    spectra['t'].append(state.t); spectra['Ek'].append(Ek0)
    spectra['Zk'].append(Zk0)
    decorr = {'0.95': None, '0.5': None}
    nan_streak, blow_t = 0, None
    prog = open(outdir / 'progress.csv', 'w', newline='')
    pw = csv.writer(prog)
    pw.writerow(['step', 't', 'wall_ms', 'energy', 'enstrophy',
                 'mean_raw', 'mean_filt', 'transfer_raw', 'transfer_filt',
                 'traj_rel_l2', 'corr', 'int_chi_u', 'int_chi_v'])
    step_ms = []
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    def status(line2=''):
        (outdir / 'status.md').write_text(
            f"# rollout {r.name} / {args.mode}\n\n"
            f"t = {state.t:.3f} / {args.t_end} (step dt {dt:.2e})\n\n"
            f"{line2}\n")

    for it in range(steps):
        tic = time.perf_counter()
        solver.step(state)
        if dev.type == 'cuda' and it < args.profile_steps:
            torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - tic)
        if it < args.profile_steps:
            step_ms.append(ms)

        finite = bool(torch.isfinite(state.qh.real).all())
        nan_streak = 0 if finite else nan_streak + 1
        if nan_streak >= 2:
            (outdir / 'NAN_ABORT.txt').write_text(
                f"2 consecutive non-finite steps at t={state.t:.5f} "
                f"(step {it}). blowing_state.npy = the CURRENT (non-finite) "
                f"field; last_matched_frame.npy = last frame-cadence save "
                f"(t={ftimes[-1]:.5f}), which may predate the blow-up\n")
            np.save(outdir / 'blowing_state.npy',
                    to_physical(state.qh)[0].cpu().numpy())
            np.save(outdir / 'last_matched_frame.npy', fields[-1])
            prog.close()
            status(f"**NAN ABORT** at t={state.t:.3f}")
            sys.exit(9)
        if not finite and blow_t is None:
            blow_t = state.t

        b = forcing.budget if forcing is not None else {}
        omp = to_physical(state.qh)[0]
        up = to_physical(state.uh)[0].double()
        vp = to_physical(state.vh)[0].double()
        icu = float((chi_t * up).sum() * dA)      # ORDER F body integrals
        icv = float((chi_t * vp).sum() * dA)
        E = float((omp ** 2).mean())          # enstrophy proxy (resolved)
        ph = solver.derivative.inv_laplacian * state.qh
        En = float((to_physical(ph)[0] * (-omp)).mean())   # energy proxy

        traj, corr = '', ''
        if next_frame < frame_times.size and \
                state.t >= frame_times[next_frame] - dt / 2:
            ref = torch.from_numpy(
                r.omega[next_frame].astype(np.float64)).to(dev)
            ov = omp.double()[valid_t]
            rv = ref[valid_t]
            traj = float((ov - rv).norm() / rv.norm())
            a = ov - ov.mean()
            bb = rv - rv.mean()
            corr = float((a @ bb) / (a.norm() * bb.norm() + 1e-300))
            for thr in ('0.95', '0.5'):
                if decorr[thr] is None and corr < float(thr):
                    decorr[thr] = state.t
            fields.append(omp.float().cpu().numpy())
            ftimes.append(state.t)
            if (next_frame - fi0) % args.spec_every == 0:
                Ek, Zk = radial_spectra(
                    omp.double().cpu().numpy(), r.Ny, r.Nx, mask=r.valid,
                    L_dom=Lx_solver)
                spectra['t'].append(state.t)
                spectra['Ek'].append(Ek); spectra['Zk'].append(Zk)
            next_frame += 1
            status(f"traj rel-L2 {traj:.3f}, corr {corr:.3f} at frame "
                   f"{next_frame - 1}; decorr95={decorr['0.95']} "
                   f"decorr50={decorr['0.5']}")

        pw.writerow([it, f"{state.t:.5f}", f"{ms:.2f}", f"{En:.6e}",
                     f"{E:.6e}",
                     b.get('mean_raw', ''), b.get('mean_filt', ''),
                     b.get('transfer_raw', ''), b.get('transfer_filt', ''),
                     traj, corr, f"{icu:.9e}", f"{icv:.9e}"])
    prog.close()

    # ---- artifacts + summary --------------------------------------------- #
    np.save(outdir / 'fields.npy', np.stack(fields))
    np.save(outdir / 'field_times.npy', np.array(ftimes))
    # The k axis travels WITH the spectrum (CONVENTIONS section 1 / L019):
    # a consumer must never have to re-derive it, and a bare index axis is
    # a factor (L/2pi)^2 = 16 in anything quadratic.
    import metrics as _M
    _nsh = np.shape(spectra['Zk'][0])[0]
    np.savez(outdir / 'spectra.npz', t=np.array(spectra['t']),
             Ek=np.stack(spectra['Ek']), Zk=np.stack(spectra['Zk']),
             k_idx=np.arange(_nsh),
             k_phys=_M.k_phys_shell(_nsh, Lx_solver),
             L_dom=np.float64(Lx_solver),
             metric_version=np.int64(_M.METRIC_VERSION),
             population=np.array(_M.POPULATION_STATEMENT),
             e_convention=np.array(
                 'Ek = Zk / k_phys^2 (metrics.energy_from_enstrophy, THE '
                 'E(k) RULING item 2); shells rint-binned, corner clamped'))
    peak_mb = (torch.cuda.max_memory_allocated() / 2**20
               if dev.type == 'cuda' else float('nan'))
    tmr = forcing.timers if forcing is not None else {}
    calls = max(tmr.get('calls', 0), 1)
    med_ms = float(np.median(step_ms)) if step_ms else float('nan')
    lines = [
        f"# rollout summary — {r.name} / {args.mode}",
        "",
        f"horizon reached: t = {state.t:.3f} (target {args.t_end})",
        f"stability ledger: "
        + (f"BLOWUP at t={blow_t:.3f}" if blow_t is not None
           else f"stable to t={state.t:.3f}"),
        f"decorrelation: corr<0.95 at t={decorr['0.95']}, "
        f"corr<0.5 at t={decorr['0.5']}",
        "",
        "## R5 profiling",
        f"median step wall (first {len(step_ms)} steps, synced): "
        f"{med_ms:.2f} ms",
        f"CNN forward total: {tmr.get('cnn_s', 0):.2f} s "
        f"({1e3 * tmr.get('cnn_s', 0) / calls:.2f} ms/step)",
        f"filter chain total: {tmr.get('filter_s', 0):.2f} s "
        f"({1e3 * tmr.get('filter_s', 0) / calls:.2f} ms/step)",
        f"peak CUDA memory: {peak_mb:.0f} MiB",
        "",
        f"frames matched: {len(ftimes)}; spectra snapshots: "
        f"{len(spectra['t'])}",
    ]
    (outdir / 'summary.md').write_text('\n'.join(lines) + '\n')
    status('COMPLETE — see summary.md')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
