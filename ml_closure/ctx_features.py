"""
Window-context block for the HYBRID residual GP (Sanaa mandate 2026-08-16:
"the GP receives the inputs that distinguish cases (the one the gate used)
... so long as the gp predicts the cnn residual and detects OOD samples").

WHY THIS EXISTS. The production residual SVGP's predictive variance is an
input-space novelty measure and 33 of its 36 axes route through the frozen
CNN encoder, which has collapsed the directions that distinguish an unseen
obstacle (measured: Mahalanobis AUROC 0.390-0.434 on the cape vs an ID-vs-ID
null band [0.497, 0.534] -- docs/UQ_GP_VS_GATE_2026-08-17.md). The
input-space density gate separates the same members at AUROC 0.82/0.98/1.00
on per-window FLOW summaries of the coarse state (ood_gate.py /
ood_summaries.py). This module carries exactly those discriminating features
into the GP input as a per-window CONTEXT block, alongside the existing
per-pixel block.

FEATURES. ctx_feature_names() = ood_summaries.feature_names(with_pi=False)
minus {zeta, zeta_dot, U}: zeta/zeta_dot are already per-pixel GP axes, and
the submarine gate dropped all three as zero-variance yet still scored
AUROC 1.00 -- the discriminating power is in the flow statistics
(slope_closure, logZ_total, band fractions, omega* moments near/far,
u_std, v_std). with_pi is never allowed here: the context must be
computable on a rollout, where no truth Pi exists (the gate's own design
constraint).

WINDOWING / JOIN. Windows are chunked by the GATE'S OWN code
(ood_summaries.window_summaries: consecutive frames, window_frames per
chunk, median-aggregated; ONLY the last chunk of a member may be short --
the FPCape-tel tail, t_end = 50.4, lands there). window_context() returns
the exact frame -> window map read from window_summaries' own meta, and
hard-fails on any gap, duplicate, or non-tail short window. The per-window
row is constant across the pixels of its window BY DESIGN: epistemic
novelty is a window-level property; aleatoric error magnitude is per-pixel.

POPULATIONS (L001). One context row per window of `window_frames`
consecutive split frames of one member. Pixel/spectral populations inside
each feature: ood_summaries module docstring (valid mask; valid-zeroed
full-frame spectra). The scaler (mean/std per axis) is fitted on TRAIN
windows only; val and member rows are standardized by that stored TRAIN
scaler. Zero-variance axes are excluded from the block by the gate's R4
ridge-floor rule (fit_axis_scaler below -- the SAME function ood_gate.py
now imports, so trainer and gate share one production implementation).

Run FROM ml_closure/ (flat sibling imports).
"""

import numpy as np
import torch

from dataset_piff import split_frames
from ood_summaries import (N_REGIONS, feature_names, frame_summary_region,
                           region_feature_names, window_summaries)

# axes of the gate's feature vector EXCLUDED from the context block
CTX_EXCLUDED = ('zeta', 'zeta_dot', 'U')

POP_CTX = ('context rows: one per window of window_frames consecutive split '
           'frames per member (gate chunking, ood_summaries.window_summaries;'
           ' last window per member may be short); per-feature pixel/spectral'
           ' populations per ood_summaries docstring; scaler fitted on TRAIN '
           'windows only, applied to every consumer')


def ctx_feature_names():
    """Flow-statistics context block = gate features minus the schedule
    scalars (see module docstring). Order = the gate's own order."""
    return [n for n in feature_names(with_pi=False) if n not in CTX_EXCLUDED]


def fit_axis_scaler(X):
    """Per-axis standardization with the gate's R4 ridge-floor rule: a
    zero-variance axis gets scale 1 and kept=False (excluded downstream) --
    dividing a novel member's offset by a degenerate scale is the ridge-floor
    artifact of UQ_PLAN_OOD R4, not a measurement. This function IS the
    production rule (ood_gate.cmd_fit imports it)."""
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    kept = sd > 1e-12 * np.maximum(np.abs(mu), 1.0)
    return {'mu': mu, 'sd': np.where(kept, sd, 1.0),
            'kept': kept.astype(bool)}


def apply_axis_scaler(X, scaler):
    """Standardize by a fitted scaler and drop the not-kept axes."""
    X = np.asarray(X, dtype=np.float64)
    kept = np.asarray(scaler['kept'], dtype=bool)
    return ((X - np.asarray(scaler['mu'])) / np.asarray(scaler['sd']))[:, kept]


def window_context(r, frames, conf, window_frames):
    """Per-window context vectors + EXACT frame->window map for one member.

    r = RunData(-alike); frames = sorted frame indices (ascending -- the
    chunking is order-dependent, so unsorted input is an error, never
    silently re-sorted); window_frames = the gate's window length.

    Returns (C (n_win, n_ctx) float64, win_meta, f2w dict frame->window_row).

    JOIN GUARANTEES (hard failures, not warnings):
      * every input frame appears in exactly one window (coverage, no dupes);
      * only the LAST window may hold fewer than window_frames frames (the
        documented member-tail case, e.g. FPCape-tel ending at t=50.4);
      * all features finite (L016).
    """
    frames = _checked_frames(r, frames, window_frames)
    X, meta = window_summaries(r, frames, conf,
                               window_frames=int(window_frames),
                               with_pi=False)
    names = feature_names(with_pi=False)
    keep_idx = [names.index(n) for n in ctx_feature_names()]
    C = X[:, keep_idx]
    f2w = _exact_join(r, frames, meta, window_frames)
    if not np.isfinite(C).all():
        bad = [ctx_feature_names()[j]
               for j in np.flatnonzero(~np.isfinite(C).all(axis=0))]
        raise ValueError(f'{r.name}: non-finite context features {bad}')
    return C, meta, f2w


def _checked_frames(r, frames, window_frames):
    """Shared input validation for the window chunking (order-dependent)."""
    frames = [int(f) for f in frames]
    if not frames:
        raise ValueError(f'{r.name}: no frames for context windows')
    if frames != sorted(frames) or len(set(frames)) != len(frames):
        raise ValueError(f'{r.name}: context frames must be sorted and '
                         f'unique (chunking is order-dependent)')
    if window_frames < 1:
        raise ValueError(f'window_frames={window_frames} must be >= 1')
    return frames


def _exact_join(r, frames, meta, window_frames):
    """Exact frame->window map with the hard join guarantees (coverage, no
    duplicates, only the member tail short). ONE implementation shared by
    the global and region-resolved context paths."""
    f2w = {}
    for wi, m in enumerate(meta):
        if wi < len(meta) - 1 and len(m['frames']) != window_frames:
            raise ValueError(
                f"{r.name}: window {wi} has {len(m['frames'])} frames but is "
                f"not the last window -- only the member tail may be short")
        for fi in m['frames']:
            if int(fi) in f2w:
                raise ValueError(f'{r.name}: frame {fi} assigned to two '
                                 f'windows -- join is not exact')
            f2w[int(fi)] = wi
    if set(f2w) != set(frames):
        missing = sorted(set(frames) - set(f2w))
        extra = sorted(set(f2w) - set(frames))
        raise ValueError(f'{r.name}: frame->window coverage broken '
                         f'(missing {missing[:5]}, extra {extra[:5]})')
    return f2w


def window_context_region(r, frames, conf, window_frames):
    """REGION-RESOLVED per-window context for one member (next-gen residual
    GP, 2026-08-17): same gate chunking/median machinery as window_context
    (window_summaries with summary_fn=frame_summary_region -- L004, one
    implementation), rows reshaped to (n_win, N_REGIONS, n_ax) where region
    row k = [4 GLOBAL spectral | 6 summaries of region k's fluid pixels].
    The spectral block is identical across a window's three region rows by
    construction (decision (a): full-frame FFT quantities stay global).
    Join guarantees identical to window_context."""
    frames = _checked_frames(r, frames, window_frames)
    X, meta = window_summaries(r, frames, conf,
                               window_frames=int(window_frames),
                               summary_fn=frame_summary_region)
    n_ax = len(region_feature_names())
    n_spec, n_reg_ax = 4, n_ax - 4
    if X.shape[1] != n_spec + N_REGIONS * n_reg_ax:
        raise ValueError(f'{r.name}: region summary width {X.shape[1]} != '
                         f'{n_spec} + {N_REGIONS}x{n_reg_ax}')
    C = np.empty((X.shape[0], N_REGIONS, n_ax), dtype=np.float64)
    for k in range(N_REGIONS):
        C[:, k, :n_spec] = X[:, :n_spec]
        C[:, k, n_spec:] = X[:, n_spec + k * n_reg_ax:
                             n_spec + (k + 1) * n_reg_ax]
    f2w = _exact_join(r, frames, meta, window_frames)
    if not np.isfinite(C).all():
        bad = [region_feature_names()[j] for j in
               np.flatnonzero(~np.isfinite(C).all(axis=(0, 1)))]
        raise ValueError(f'{r.name}: non-finite region context features '
                         f'{bad}')
    return C, meta, f2w


class ContextProvider:
    """(run_key, frame) -> standardized context row.

    Two constructors:
      for_training(runs, conf, window_frames)     scaler FITTED on the train
                                                  windows; rows for train+val
      for_member(run, frames, conf, meta, run_key) STORED (checkpoint) scaler
                                                  applied to one member
    lookup() hard-fails on a missing key: a pixel that cannot name its own
    window's features must never receive someone else's (no silent
    broadcast, no off-by-one).
    """

    region_resolved = False

    def __init__(self, rows, key2row, scaler, window_frames, split_of_row,
                 n_short_windows, members, row_meta=None):
        self.rows = torch.from_numpy(
            np.ascontiguousarray(rows, dtype=np.float32))
        # (n_win, n_ctx); region-resolved subclass: (n_win, N_REGIONS, n_ctx)
        self.key2row = key2row                # (run_key, frame) -> row index
        self.scaler = scaler
        self.window_frames = int(window_frames)
        self.split_of_row = split_of_row      # 'train'/'val'/'member' per row
        self.n_short_windows = n_short_windows
        self.members = members
        self.n_ctx = int(self.rows.shape[-1])
        # per-row identity: {'run_idx', 'frames', 'split'} -- the inverse of
        # key2row, used by the window-stratified inducing init
        self.row_meta = row_meta

    # ------------------------------------------------------------------ #
    @classmethod
    def for_training(cls, runs, conf, window_frames):
        raw, split_of_row, key2row = [], [], {}
        train_rows_idx = []
        n_short, n_row = {}, 0
        row_meta = []
        members = [r.name for r in runs]
        for split in ('train', 'val'):
            per_run = {}
            for ri, fi in split_frames(runs, split, conf):
                per_run.setdefault(ri, []).append(int(fi))
            for ri in sorted(per_run):
                fis = sorted(per_run[ri])
                C, meta, f2w = window_context(runs[ri], fis, conf,
                                              window_frames)
                # INDEPENDENT count check (L008): expected window count from
                # split_frames alone vs window_summaries' own chunking.
                n_expect = int(np.ceil(len(fis) / window_frames))
                if C.shape[0] != n_expect:
                    raise SystemExit(
                        f'{runs[ri].name} [{split}]: {C.shape[0]} windows '
                        f'from window_summaries vs {n_expect} expected from '
                        f'{len(fis)} split frames / {window_frames}')
                for fi, wi in f2w.items():
                    key = (int(ri), int(fi))
                    if key in key2row:
                        raise SystemExit(
                            f'{runs[ri].name}: frame {fi} present in more '
                            f'than one split -- the time split is broken')
                    key2row[key] = n_row + wi
                if split == 'train':
                    train_rows_idx.extend(range(n_row, n_row + C.shape[0]))
                short = sum(1 for m in meta
                            if len(m['frames']) != window_frames)
                if short:
                    n_short[f'{runs[ri].name}/{split}'] = short
                raw.append(C)
                split_of_row.extend([split] * C.shape[0])
                row_meta.extend({'run_idx': int(ri),
                                 'frames': [int(f) for f in m['frames']],
                                 'split': split} for m in meta)
                n_row += C.shape[0]
        X = np.concatenate(raw, axis=0)
        scaler = fit_axis_scaler(X[train_rows_idx])
        Z = apply_axis_scaler(X, scaler)
        prov = cls(Z, key2row, scaler, window_frames,
                   split_of_row, n_short, members, row_meta=row_meta)
        prov.n_windows_train = len(train_rows_idx)
        prov.n_windows_val = n_row - len(train_rows_idx)
        return prov

    # ------------------------------------------------------------------ #
    @classmethod
    def for_member(cls, run, frames, conf, meta, run_key=0):
        """Rows for ONE member, standardized by the STORED (checkpoint)
        scaler. `meta` = the ckpt's ctx dict (see trainer).

        DISPATCH: a region-resolved checkpoint (input_space 'region')
        returns a RegionContextProvider -- every consumer keeps calling
        ContextProvider.for_member and gets the provider the checkpoint
        was trained with (L004)."""
        if cls is ContextProvider and meta.get('input_space') == 'region':
            return RegionContextProvider.for_member(run, frames, conf, meta,
                                                    run_key=run_key)
        names_now = ctx_feature_names()
        names_ck = [str(s) for s in meta['names_all']]
        if names_now != names_ck:
            raise SystemExit(
                f'ctx feature list drifted since the checkpoint was written: '
                f'ckpt {names_ck} vs code {names_now} -- refusing a silent '
                f'axis mismatch')
        fis = sorted(int(f) for f in frames)
        C, wmeta, f2w = window_context(run, fis, conf,
                                       int(meta['window_frames']))
        scaler = {'mu': np.asarray(meta['scaler_mu'], dtype=np.float64),
                  'sd': np.asarray(meta['scaler_sd'], dtype=np.float64),
                  'kept': np.asarray(meta['scaler_kept'], dtype=bool)}
        Z = apply_axis_scaler(C, scaler)
        key2row = {(int(run_key), int(fi)): wi for fi, wi in f2w.items()}
        short = sum(1 for m in wmeta if len(m['frames'])
                    != int(meta['window_frames']))
        return cls(Z, key2row, scaler, int(meta['window_frames']),
                   ['member'] * Z.shape[0],
                   {run.name: short} if short else {}, [run.name])

    # ------------------------------------------------------------------ #
    def lookup(self, run_ids, frame_ids):
        """(B,) run keys + (B,) frame indices -> (B, n_ctx) float32 rows
        (CPU; caller moves to device). Missing key = hard error."""
        rk = [int(v) for v in torch.as_tensor(run_ids).reshape(-1)]
        fk = [int(v) for v in torch.as_tensor(frame_ids).reshape(-1)]
        if len(rk) != len(fk):
            raise SystemExit(f'ctx lookup: {len(rk)} run keys vs '
                             f'{len(fk)} frame keys')
        idx = []
        for a, b in zip(rk, fk):
            try:
                idx.append(self.key2row[(a, b)])
            except KeyError:
                raise SystemExit(
                    f'ctx lookup: (run={a}, frame={b}) has no context window '
                    f'-- the frame is outside the split/window this provider '
                    f'was built for; refusing a silent substitute') from None
        return self.rows[idx]

    def rows_for_split(self, split):
        sel = [i for i, s in enumerate(self.split_of_row) if s == split]
        return self.rows[sel]

    def train_windows(self):
        """[(row_idx, run_idx, frames), ...] for every TRAIN window -- the
        stratification units of the hybrid inducing init (each contributes
        its EXACT standardized ctx row)."""
        if self.row_meta is None:
            raise SystemExit('train_windows() needs a for_training provider')
        return [(i, m['run_idx'], m['frames'])
                for i, m in enumerate(self.row_meta)
                if m['split'] == 'train']

    def axis_names_all(self):
        """Names of the UNFILTERED axes this provider's scaler ranges over
        (kept mask indexes into this list). Region provider overrides."""
        return ctx_feature_names()

    def scaler_meta(self):
        """The ctx dict a ContextProvider.for_member needs -- the same keys
        the trainer stores in the checkpoint."""
        return {'n_ctx': self.n_ctx,
                'window_frames': self.window_frames,
                'names_all': self.axis_names_all(),
                'scaler_mu': np.asarray(self.scaler['mu']),
                'scaler_sd': np.asarray(self.scaler['sd']),
                'scaler_kept': np.asarray(self.scaler['kept'])}

    def describe(self):
        return {'n_ctx': self.n_ctx,
                'window_frames': self.window_frames,
                'names_kept': [n for n, k in zip(self.axis_names_all(),
                                                 self.scaler['kept']) if k],
                'names_dropped': [n for n, k in zip(self.axis_names_all(),
                                                    self.scaler['kept'])
                                  if not k],
                'n_windows_train': getattr(self, 'n_windows_train', None),
                'n_windows_val': getattr(self, 'n_windows_val', None),
                'n_short_windows': self.n_short_windows,
                'members': self.members,
                'population': (POP_CTX_REGION if self.region_resolved
                               else POP_CTX)}


POP_CTX_REGION = (
    'region-resolved context rows: one (N_REGIONS, n_ctx) row-triple per '
    'window of window_frames consecutive split frames per member (gate '
    'chunking via window_summaries -- same machinery as the global block); '
    'region row k = [4 GLOBAL full-frame spectral summaries | 6 moment/std '
    'summaries over valid & region==k fluid pixels] (the sigma_loc '
    'partition); the om near/far pairs of the gate collapse to the own-'
    'region moments; scaler fitted on the FLATTENED TRAIN (window, region) '
    'row population -- exactly the population of distinct rows a training '
    'pixel can read -- applied to every consumer')


class RegionContextProvider(ContextProvider):
    """(run_key, frame) -> (N_REGIONS, n_ctx) standardized region rows.

    The region-resolved context block (Sanaa next-gen residual GP,
    2026-08-17). rows is (n_win, N_REGIONS, n_ctx); lookup() returns
    (B, N_REGIONS, n_ctx) and the consumer selects each pixel's OWN
    region's row by the dataset's `reg` plane -- the sigma_loc table read
    (sig_rms[reg, .]) applied to the context table (L004). Never
    concatenate the three region rows into one pixel vector: that is the
    dimension-dilution disease this campaign cured twice.

    Standardization/whitening population: the FLATTENED (window, region)
    TRAIN rows. The spectral columns repeat identically across a window's
    three rows, which leaves their mean/std unchanged (exact 3x
    duplication) and defines the covariance over precisely the row
    population pixels read."""

    region_resolved = True
    n_regions = N_REGIONS
    # per-pixel columns the region GP input carries IN ADDITION to the
    # production extras: xi (the sigc plane) and the region id
    extra_pixel_cols = 2

    def axis_names_all(self):
        return region_feature_names()

    # ------------------------------------------------------------------ #
    @classmethod
    def for_training(cls, runs, conf, window_frames):
        raw, split_of_row, key2row = [], [], {}
        train_rows_idx = []
        n_short, n_row = {}, 0
        row_meta = []
        members = [r.name for r in runs]
        for split in ('train', 'val'):
            per_run = {}
            for ri, fi in split_frames(runs, split, conf):
                per_run.setdefault(ri, []).append(int(fi))
            for ri in sorted(per_run):
                fis = sorted(per_run[ri])
                C, meta, f2w = window_context_region(runs[ri], fis, conf,
                                                     window_frames)
                # INDEPENDENT count check (L008): expected window count from
                # split_frames alone vs window_summaries' own chunking.
                n_expect = int(np.ceil(len(fis) / window_frames))
                if C.shape[0] != n_expect:
                    raise SystemExit(
                        f'{runs[ri].name} [{split}]: {C.shape[0]} windows '
                        f'from window_summaries vs {n_expect} expected from '
                        f'{len(fis)} split frames / {window_frames}')
                for fi, wi in f2w.items():
                    key = (int(ri), int(fi))
                    if key in key2row:
                        raise SystemExit(
                            f'{runs[ri].name}: frame {fi} present in more '
                            f'than one split -- the time split is broken')
                    key2row[key] = n_row + wi
                if split == 'train':
                    train_rows_idx.extend(range(n_row, n_row + C.shape[0]))
                short = sum(1 for m in meta
                            if len(m['frames']) != window_frames)
                if short:
                    n_short[f'{runs[ri].name}/{split}'] = short
                raw.append(C)
                split_of_row.extend([split] * C.shape[0])
                row_meta.extend({'run_idx': int(ri),
                                 'frames': [int(f) for f in m['frames']],
                                 'split': split} for m in meta)
                n_row += C.shape[0]
        X = np.concatenate(raw, axis=0)              # (n_win, R, n_ax)
        n_ax = X.shape[-1]
        # scaler population: FLATTENED TRAIN (window, region) rows -- the
        # population of distinct rows a training pixel can read (spectral
        # columns duplicated 3x exactly => their mu/sd equal the per-window
        # values)
        scaler = fit_axis_scaler(X[train_rows_idx].reshape(-1, n_ax))
        Z = apply_axis_scaler(X.reshape(-1, n_ax), scaler) \
            .reshape(X.shape[0], N_REGIONS, -1)
        prov = cls(Z, key2row, scaler, window_frames,
                   split_of_row, n_short, members, row_meta=row_meta)
        prov.n_windows_train = len(train_rows_idx)
        prov.n_windows_val = n_row - len(train_rows_idx)
        return prov

    # ------------------------------------------------------------------ #
    @classmethod
    def for_member(cls, run, frames, conf, meta, run_key=0):
        """Region rows for ONE member, standardized by the STORED
        (checkpoint) scaler."""
        names_now = region_feature_names()
        names_ck = [str(s) for s in meta['names_all']]
        if names_now != names_ck:
            raise SystemExit(
                f'region ctx feature list drifted since the checkpoint was '
                f'written: ckpt {names_ck} vs code {names_now} -- refusing '
                f'a silent axis mismatch')
        fis = sorted(int(f) for f in frames)
        C, wmeta, f2w = window_context_region(run, fis, conf,
                                              int(meta['window_frames']))
        scaler = {'mu': np.asarray(meta['scaler_mu'], dtype=np.float64),
                  'sd': np.asarray(meta['scaler_sd'], dtype=np.float64),
                  'kept': np.asarray(meta['scaler_kept'], dtype=bool)}
        Z = apply_axis_scaler(C.reshape(-1, C.shape[-1]), scaler) \
            .reshape(C.shape[0], N_REGIONS, -1)
        key2row = {(int(run_key), int(fi)): wi for fi, wi in f2w.items()}
        short = sum(1 for m in wmeta if len(m['frames'])
                    != int(meta['window_frames']))
        return cls(Z, key2row, scaler, int(meta['window_frames']),
                   ['member'] * Z.shape[0],
                   {run.name: short} if short else {}, [run.name])

    # ------------------------------------------------------------------ #
    def rows_flat_for_split(self, split):
        """(n_split_windows * N_REGIONS, n_ctx) -- the flattened (window,
        region) row population of a split (whitener / NN-distance
        operand)."""
        rows = self.rows_for_split(split)
        return rows.reshape(-1, rows.shape[-1])
