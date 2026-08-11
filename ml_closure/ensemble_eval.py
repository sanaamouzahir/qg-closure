"""
Anchored-ensemble evaluator (UQ replacement METHOD 1, eval side).

An ENSEMBLE MANIFEST is a json file:
    {"kind": "cnn_ensemble", "members": ["runs_piff/<run_k0>/best.pt", ...],
     "sha256": {...}, "note": "..."}
Member paths are resolved relative to the manifest's own directory when not
absolute. All members must share the conf 'model' and 'data' sections and
(consequently) byte-close sigma_loc buffers -- the frozen standardization
must be single-valued or the ensemble mean/std are not defined in one unit
system (checked at load, hard error).

Outputs everywhere: pointwise MEAN of the K standardized predictions and
the UNBIASED (K-1) member STD -- the deep-ensemble epistemic spread.
Physical units via the shared sigma_loc, exactly the training contract.

This module replaces the GP mean/sigma in the evaluate-only passenger:
closure_forcing.ClosureForcing accepts a manifest path wherever it took a
checkpoint, and nr_perfect_run's NR_GP_CKPT can point at one (evaluate-only;
NOTHING is ever injected -- the passenger contract is unchanged).

CLI:
  make-manifest:  python ensemble_eval.py make-manifest --out ens.json C1 C2 ...
  apriori:        python ensemble_eval.py apriori --manifest ens.json \
                      --runs <run_dir> [...] --out <dir> [--t-lo T --t-hi T]
                      [--n-frames 8] [--device cpu]
    Per member run dir: per-frame ensemble mean/std vs the stored target,
    Spearman(std, |err|) (the OOD-relevant ranking signal), coverage at
    1/2 std (Gaussian nominal 0.683/0.955), per-member RMSE. Population =
    RunData.valid (the training valid mask; L001) on full frames.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset_piff import RunData, _f
from model_cnn import PiffCNN


def _sha256(p, nbytes=None):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class EnsembleCNN(nn.Module):
    """K frozen PiffCNN members behind one PiffCNN-shaped surface:
    forward() = member-MEAN standardized prediction (so every consumer of a
    single CNN sees the ensemble mean), member_stack() = the (K,B,H,W)
    member predictions, member_std() = unbiased std. sigma_loc and the
    use_* flags delegate to member 0 (asserted identical across members)."""

    def __init__(self, models, meta=None):
        super().__init__()
        if len(models) < 2:
            raise ValueError(f"ensemble needs >= 2 members, got {len(models)}")
        self.members = nn.ModuleList(models)
        self.meta = meta or {}
        m0 = models[0]
        for flag in ('use_zeta_dot', 'use_lap_input', 'use_psi_input',
                     'use_region_input', 'use_region_sigma'):
            v0 = bool(getattr(m0, flag, False))
            for j, m in enumerate(models[1:], 1):
                if bool(getattr(m, flag, False)) != v0:
                    raise ValueError(f"ensemble member {j}: {flag} differs")
            setattr(self, flag, v0)
        self.sdf_clip_D = m0.sdf_clip_D
        # sigma_loc buffers must agree: computed deterministically from the
        # same (conf, data, split), so equality is expected; a mismatch
        # means the members trained on different pools -- refuse.
        for j, m in enumerate(models[1:], 1):
            for buf in ('sig_rms', 'sig_edges', 'sig_centers'):
                a, b = getattr(m0, buf), getattr(m, buf)
                if a.shape != b.shape or not torch.allclose(
                        a, b, rtol=1e-5, atol=1e-8):
                    raise ValueError(
                        f"ensemble member {j}: {buf} differs from member 0 "
                        f"-- members were standardized on different pools; "
                        f"the ensemble mean/std would mix unit systems")
            if m0.use_zeta_dot and not torch.allclose(m0.zdot_sd, m.zdot_sd):
                raise ValueError(f"ensemble member {j}: zdot_sd differs")

    @property
    def K(self):
        return len(self.members)

    # frozen-constant passthroughs (asserted identical across members in
    # __init__): consumers like ClosureForcing.manifest() read these off
    # "the model" without knowing it is an ensemble
    @property
    def sig_rms(self):
        return self.members[0].sig_rms

    @property
    def sig_edges(self):
        return self.members[0].sig_edges

    @property
    def sig_centers(self):
        return self.members[0].sig_centers

    @property
    def zdot_sd(self):
        return self.members[0].zdot_sd

    @property
    def lap_scale(self):
        return self.members[0].lap_scale

    def sigma_loc(self, x, reg=None, sigc=None):
        return self.members[0].sigma_loc(x, reg, sigc)

    def member_stack(self, x, zeta, zeta_dot=None, lap=None, psi=None,
                     reg=None):
        """(K, B, H, W) standardized member predictions."""
        return torch.stack([m(x, zeta, zeta_dot, lap, psi, reg)
                            for m in self.members], dim=0)

    def forward(self, x, zeta, zeta_dot=None, lap=None, psi=None, reg=None):
        return self.member_stack(x, zeta, zeta_dot, lap, psi, reg).mean(0)

    def member_std(self, x, zeta, zeta_dot=None, lap=None, psi=None,
                   reg=None):
        """Unbiased (K-1) member std, standardized units."""
        return self.member_stack(x, zeta, zeta_dot, lap, psi,
                                 reg).std(0, unbiased=True)

    def film_norms(self):
        return self.members[0].film_norms()


def load_ensemble(manifest_path, device='cpu'):
    """-> (EnsembleCNN in eval mode on device, conf of member 0, info dict).
    Conf compatibility: the 'model' and 'data' sections must be identical
    across members (json-canonical compare)."""
    mp = Path(manifest_path)
    man = json.loads(mp.read_text())
    if man.get('kind') != 'cnn_ensemble':
        raise ValueError(f"{mp}: kind={man.get('kind')!r} != 'cnn_ensemble'")
    paths = [Path(p) if Path(p).is_absolute() else (mp.parent / p)
             for p in man['members']]
    models, confs, epochs = [], [], []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"ensemble member missing: {p}")
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = PiffCNN(ck['conf'])
        m.load_state_dict(ck['model'])
        m.eval()
        for q in m.parameters():
            q.requires_grad_(False)
        models.append(m.to(device))
        confs.append(ck['conf'])
        epochs.append(int(ck.get('epoch', -1)))
    c0 = confs[0]
    for j, c in enumerate(confs[1:], 1):
        for sec in ('model', 'data'):
            if json.dumps(c.get(sec), sort_keys=True, default=str) != \
                    json.dumps(c0.get(sec), sort_keys=True, default=str):
                raise ValueError(f"member {j} ({paths[j]}): conf[{sec!r}] "
                                 f"differs from member 0 -- not one ensemble")
    info = {'manifest': str(mp), 'members': [str(p) for p in paths],
            'epochs': epochs, 'K': len(models),
            'sha256': {str(p): _sha256(p)[:16] for p in paths}}
    ens = EnsembleCNN(models, meta=info).to(device)
    ens.eval()
    print(f"[ensemble] {len(models)} members loaded from {mp} "
          f"(epochs {epochs})", flush=True)
    return ens, c0, info


# ------------------------------------------------------------------ #
# a-priori evaluation
# ------------------------------------------------------------------ #
def _spearman(a, b):
    """Spearman rank correlation via rank transform + Pearson (no scipy
    dependency at eval time; ties get ordinal ranks -- fields are
    continuous so ties are measure-zero)."""
    ra = np.empty(a.size); ra[np.argsort(a, kind='stable')] = np.arange(a.size)
    rb = np.empty(b.size); rb[np.argsort(b, kind='stable')] = np.arange(b.size)
    ra = (ra - ra.mean()) / max(ra.std(), 1e-30)
    rb = (rb - rb.mean()) / max(rb.std(), 1e-30)
    return float((ra * rb).mean())


@torch.no_grad()
def eval_run(ens, conf, run_dir, device, t_lo=None, t_hi=None, n_frames=8):
    """Full-frame ensemble eval on one member dir. Returns per-frame rows +
    accumulated maps. Population: RunData.valid (training mask, L001)."""
    r = RunData(run_dir, conf)
    dc = conf['data']
    lo = _f(t_lo) if t_lo is not None else _f(dc['t_val_lo'])
    hi = _f(t_hi) if t_hi is not None else _f(dc['t_val_hi']) + 1e-9
    fis = r.frames_in(lo, hi)
    if fis.size == 0:      # truncated member: fall back to its last 20%
        fis = np.arange(int(0.8 * r.T), r.T)
        print(f"[ensemble-eval] {r.name}: window [{lo},{hi}) empty -> "
              f"fallback last-20% frames t in "
              f"[{r.times[fis[0]]:.2f},{r.times[fis[-1]]:.2f}]", flush=True)
    sel = fis[np.linspace(0, fis.size - 1,
                          min(n_frames, fis.size)).astype(int)]
    rows = []
    sum_mean = np.zeros((r.Ny, r.Nx)); sum_std = np.zeros((r.Ny, r.Nx))
    for fi in sel:
        x, y, m, zeta, zdot, g, lap, psi, reg, sigc = r.full_frame(int(fi))
        x = x[None].to(device); y = y.to(device); m = m.to(device)
        zt = zeta[None].to(device); zd = zdot[None].to(device)
        lp = lap[None].to(device) if (lap is not None and ens.use_lap_input) \
            else None
        ps = psi[None].to(device) if (psi is not None and ens.use_psi_input) \
            else None
        rg = reg[None].to(device) if reg is not None else None
        sc = sigc[None].to(device) if sigc is not None else None
        stack = ens.member_stack(x, zt, zd if ens.use_zeta_dot else None,
                                 lp, ps, rg)             # (K,1,H,W) std units
        sig = ens.sigma_loc(x, rg, sc)                   # (1,H,W)
        mean_ph = (stack.mean(0) * sig)[0]               # physical Pi*
        std_ph = (stack.std(0, unbiased=True) * sig)[0]
        mv = m[0] if m.dim() == 3 else m
        mm = mv.cpu().numpy().astype(bool)
        e = (mean_ph - y).cpu().numpy()[mm]
        s = std_ph.cpu().numpy()[mm]
        yv = y.cpu().numpy()[mm]
        per_mem_rmse = [float(np.sqrt((((stack[k, 0] * sig[0] - y)
                                        .cpu().numpy()[mm]) ** 2).mean()))
                        for k in range(ens.K)]
        z = e / np.maximum(s, 1e-30)
        rows.append({
            'member': r.name, 'frame': int(fi), 't': float(r.times[fi]),
            'n_px': int(mm.sum()),
            'rmse_mean': float(np.sqrt((e ** 2).mean())),
            'rmse_members_mean': float(np.mean(per_mem_rmse)),
            'rmse_members': per_mem_rmse,
            'std_med': float(np.median(s)),
            'std_p90': float(np.percentile(s, 90)),
            'spearman_std_abserr': _spearman(s, np.abs(e)),
            'z2_mean': float((z ** 2).mean()),
            'cov68': float((np.abs(z) <= 1.0).mean()),
            'cov95': float((np.abs(z) <= 2.0).mean()),
            'truth_rms': float(np.sqrt((yv ** 2).mean()))})
        sum_mean += np.where(mm, mean_ph.cpu().numpy(), 0.0)
        sum_std += np.where(mm, std_ph.cpu().numpy(), 0.0)
    maps = {'mean_pred_avg': sum_mean / len(sel),
            'std_avg': sum_std / len(sel),
            'valid': r.valid, 'frames': sel,
            'population': 'RunData.valid (training mask; L001)'}
    return rows, maps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    sub = ap.add_subparsers(dest='cmd', required=True)
    mm = sub.add_parser('make-manifest')
    mm.add_argument('--out', required=True)
    mm.add_argument('ckpts', nargs='+')
    mm.add_argument('--note', default='')
    ev = sub.add_parser('apriori')
    ev.add_argument('--manifest', required=True)
    ev.add_argument('--runs', nargs='+', required=True)
    ev.add_argument('--out', required=True)
    ev.add_argument('--t-lo', type=float, default=None)
    ev.add_argument('--t-hi', type=float, default=None)
    ev.add_argument('--n-frames', type=int, default=8)
    ev.add_argument('--device', default='cpu')
    args = ap.parse_args()

    if args.cmd == 'make-manifest':
        # validate before writing: load the ensemble once
        man = {'kind': 'cnn_ensemble',
               'members': [str(Path(c).resolve()) for c in args.ckpts],
               'sha256': {str(Path(c).resolve()): _sha256(c)
                          for c in args.ckpts},
               'note': args.note}
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(man, indent=2))
        load_ensemble(out, device='cpu')     # hard-fails on any mismatch
        print(f"[ensemble] manifest written + validated: {out}")
        return

    ens, conf, info = load_ensemble(args.manifest, device=args.device)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for rd in args.runs:
        rows, maps = eval_run(ens, conf, rd, args.device,
                              args.t_lo, args.t_hi, args.n_frames)
        all_rows += rows
        np.savez(outdir / f"ens_apriori_{Path(rd).name}.npz",
                 rows=json.dumps(rows), **maps)
    with open(outdir / 'ens_apriori.csv', 'w') as f:
        keys = [k for k in all_rows[0] if k != 'rmse_members']
        f.write(','.join(keys) + '\n')
        for row in all_rows:
            f.write(','.join(str(row[k]) for k in keys) + '\n')
    with open(outdir / 'ens_manifest_used.json', 'w') as f:
        json.dump(info, f, indent=2)
    # per-member digest
    for name in sorted({r['member'] for r in all_rows}):
        rs = [r for r in all_rows if r['member'] == name]
        print(f"[ensemble-eval] {name}: frames {len(rs)} "
              f"rmse(mean-pred) {np.mean([r['rmse_mean'] for r in rs]):.4e} "
              f"std_med {np.mean([r['std_med'] for r in rs]):.4e} "
              f"spearman(std,|err|) "
              f"{np.mean([r['spearman_std_abserr'] for r in rs]):+.3f} "
              f"cov68 {np.mean([r['cov68'] for r in rs]):.3f} "
              f"cov95 {np.mean([r['cov95'] for r in rs]):.3f}")
    print(f"[ensemble-eval] artifacts in {outdir}")


if __name__ == '__main__':
    main()
