"""pp_data.py -- one Case object that the whole paper-plot suite consumes,
loadable EITHER from a real tandem/rollout run directory OR from a synthetic
mock.  Both feed the identical figure code, so the mock certifies the exact
code path that later renders results.

L004 (truth is the target by reuse): every derived quantity here reuses the
definition from the run's own producer -- e4/tandem_true_closure.py (the
accumulator) and e4/tandem_stats_figs.py (the reductions).  Nothing is
re-derived from raw fields.  The two definitions reused verbatim are:

  * stored ``*_s_X`` accumulators are TIME MEANS already (not sums); the
    frame count lives in ``arm_n`` / ``truth_n``.  rms X = sqrt(s_X2 - s_X^2).
  * shell spectra ``s_E`` / ``s_Z`` are time means of the ring-summed
    UNNORMALIZED |fft2(field * validmask)|^2.  Checked at load time
    (``consistency`` dict) rather than assumed:

      Z: sum_k Z(k) / (2 N^2 n_valid) == 0.5 <omega^2>_valid
         Measured on the real e4 run at 1.8e-16 relative.  Z's construction
         is therefore CONFIRMED: ring-summed |fft2(omega * m)|^2, time-mean,
         unnormalised fft2, ring index = rounded integer radius.

      E: Z(k) == k_phys^2 E(k) with k_phys = 2 pi k_idx / L
         Measured on the real e4 run: holds to a few percent for
         5 <~ k_idx <~ 30, then falls away monotonically (0.66 at k=40,
         0.20 at k=100, 0.01 at k=255).

    E's CONSTRUCTION IS CONFIRMED, and the departure is EXPLAINED --
    resolved 2026-08-05, see ml_closure/metrics.py "THE E(k) RULING" for
    the full evidence.  Summary of what changed in this file's claims:

      * The accumulator is correct.  Run UNMASKED on a synthetic
        divergence-free field, the identical production code satisfies
        Z = k_phys^2 E to 6.8e-3 over k = 20..Nyquist.  E IS the ring sum
        of |u_hat|^2 + |v_hat|^2 on the rotational velocity.
      * The high-k departure is the SHARP VALID WINDOW (L013), and it is
        E's alone.  Masking does not commute with differentiation, and
        the mask-edge term is line-supported hence broadband; because Z
        is compared against k^2 E, the relative contamination of E is
        k^2 larger.  Measured against the true spectra: Z stays within
        0.88-1.17 with no trend, while E is inflated x2.5 at k=80, x9 at
        k=200 and x17 at Nyquist.  Physically, velocity is nonlocal in
        omega (Biot-Savart 1/r tail) and is still O(1) at the mask edge;
        omega is compact and nearly zero there.
      * CONSEQUENCE FOR THIS SUITE: the REPORTED energy spectrum is
        ``Case.energy_spectrum`` = Z(k)/k_phys^2, identity-consistent by
        construction.  The raw velocity shell ``shell(arm, 'E')`` is a
        diagnostic channel only and never ships without
        ``Case.identity_residual`` beside it.  Metric-v4 runs also carry
        Hann-apodized ``*_ap`` companions, which restore the identity to
        Nyquist and bound the error on E.

    ``consistency['k_identity_break']`` still carries the measured onset
    and every spectral figure marks it.

POPULATIONS (L001), as actually stored by the run -- stated, never assumed:
  * shell spectra  : VALID-masked (m^2 = m), valid-zeroed before the FFT
  * mean/rms fields: FULL coarse field (the accumulator does not mask them)
  * Pi scalars     : valid-pixel means
  * Pi shell spec  : FULL coarse field (unmasked fft2) -- differs from E/Z
The Case records each of these separately so a figure can never inherit the
wrong one.

SPECTRAL CONVENTION NOTE: this run's accumulator uses an UNNORMALIZED fft2
with ring binning by rounded integer radius, clamping every corner mode into
the last shell; PLOT_CONVENTIONS.md describes the rfft2 norm='forward'
half-spectrum pipeline.  They differ by a constant N^4 and by the corner
handling.  This module therefore (a) always drops the corner-clamp shell,
(b) reports spectra in the run's own units with the normalisation printed on
the figure, and (c) never compares absolute levels across the two pipelines
(unit-free ratios only) -- the rule in PLOT_CONVENTIONS "UNITS ACROSS
PIPELINES".
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# containers
# --------------------------------------------------------------------------


@dataclass
class Arm:
    name: str
    stats: dict = field(default_factory=dict)      # stats.npz contents
    prog: dict = field(default_factory=dict)       # progress.csv columns
    pi: dict = field(default_factory=dict)         # pi_timeseries.npz
    summary: dict = field(default_factory=dict)    # summary.json

    def has(self, key):
        return key in self.stats and np.size(self.stats[key])


@dataclass
class Case:
    label: str
    mock: bool
    geom: tuple                # (x_c, y_c, dx, dy, D)
    Nc: int
    L_dom: float
    chi: np.ndarray
    valid: np.ndarray
    region: np.ndarray
    arms: dict                 # name -> Arm  (ordered; 'truth' is separate)
    truth: dict                # truth_* accumulators (from the reference arm)
    meta: dict
    consistency: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    apriori: dict | None = None       # populated only where Pi fields exist
    cost: dict | None = None
    notes: list = field(default_factory=list)
    # PER-CURVE GRIDS.  A case is normally single-grid and this stays empty.
    # It is populated when one figure legitimately carries curves living on
    # DIFFERENT grids -- DNS on the fine mesh beside fDNS on the coarse one.
    # Each entry is {'y_over_D': array, 'cols': {station x/D: column index
    # INTO THAT CURVE'S OWN STORED ARRAY}}; a station the curve does not
    # carry raises rather than silently borrowing the case grid's column.
    arm_grids: dict = field(default_factory=dict)

    # ---- marking (DATA PROVENANCE, not the invocation flag) --------------
    @property
    def mark(self):
        """The marking kind every figure passes to pp_style.save.

        UNMARKED REQUIRES POSITIVE PROOF (incident 2026-08-05: a synthetic
        schema fixture rendered clean with metadata reading "real data",
        because marking keyed on which loader ran). A Case is 'real' only
        if its loader explicitly recorded provenance['kind'] == 'real'
        after checking the DATA; a Case that says nothing is
        'unverified' and gets banner + watermark.
        """
        if self.mock:
            return 'mock'
        k = (self.provenance or {}).get('kind')
        return k if k in ('real', 'mock', 'fixture', 'unverified')             else 'unverified'

    # ---- geometry helpers (identical formulas to tandem_stats_figs.py) ----
    @property
    def x_c(self):
        return self.geom[0]

    @property
    def y_c(self):
        return self.geom[1]

    @property
    def dx(self):
        return self.geom[2]

    @property
    def dy(self):
        return self.geom[3]

    @property
    def D(self):
        return self.geom[4]

    @property
    def ys(self):
        return (np.arange(self.Nc) + 0.5) * self.dy

    @property
    def y_over_D(self):
        return (self.ys - self.y_c) / self.D

    @property
    def xs(self):
        return (np.arange(self.Nc) + 0.5) * self.dx

    @property
    def x_over_D(self):
        return (self.xs - self.x_c) / self.D

    @property
    def edir(self):
        """Flow direction MEASURED from the truth mean field (the producer's
        convention -- the solver inlet need not be +x).

        FREE-STREAM OMISSION, fourth of its kind (2026-08-06). A rig that
        stores the ROTATIONAL velocity has <s_u> = 0 to round-off, so the
        sign of that mean is numerical noise and this property was a coin
        flip -- and it decides which side of the body every station column
        is taken from. Where the run declares the maps rotational, the free
        stream is added back before the sign is read, exactly as nd_u does.
        """
        u = float(np.mean(self.truth['s_u']))
        if (self.meta or {}).get('u_rotational'):
            U = self.U_ref
            if np.isfinite(U):
                u += U          # inlet speed; the table stores it positive
        return 1.0 if u >= 0 else -1.0

    @property
    def U_ref(self):
        """The member's reference speed U, for the ONE non-dimensionalisation
        (CONVENTIONS section 3).  Read from the run, in order of directness:

          1. meta['U_mean'] -- the mean of the rig's own recorded inlet
             series U(t), which is the definition CONVENTIONS names;
          2. the U column of the stored force table, same series;
          3. the producer's free-stream measurement on the truth mean field.

        Option 3 is LAST because it is only valid where the stored velocity
        maps are TOTAL: on a rig that stores the rotational part it measures
        ~0 and would blow up every non-dimensional quantity.  Returns nan
        rather than a guess, and the converters propagate the nan so a
        missing U shows up as an empty panel, never as a wrong number
        (L002: the constant defines the units of whatever inverts it)."""
        u = (self.meta or {}).get('U_mean')
        try:
            u = float(u)
            if np.isfinite(u) and u != 0:
                return abs(u)
        except (TypeError, ValueError):
            pass
        for a in ([self.meta.get('ref_arm')] + list(self.arms)):
            arm = self.arms.get(a) if a else None
            if arm is None:
                continue
            for key in ('truth_fine_forces', 'arm_forces'):
                F = arm.stats.get(key)
                if F is None or np.ndim(F) != 2 or np.shape(F)[1] < 4:
                    continue
                col = np.asarray(F, dtype=float)[:, 3]
                col = col[np.isfinite(col)]
                if col.size:
                    return abs(float(col.mean()))
        if (self.meta or {}).get('u_rotational'):
            return np.nan          # option 3 is invalid on a rotational rig
        try:
            band = np.abs(self.ys - self.y_c) <= 3.0 * self.D
            ix = int(round((self.x_c - self.edir * 5.0 * self.D) / self.dx
                           - 0.5)) % self.Nc
            u = float(np.mean(np.asarray(self.truth['s_u'])[band, ix]))
            return abs(u) if np.isfinite(u) and u != 0 else np.nan
        except (KeyError, ValueError, IndexError):
            return np.nan

    def ix_at(self, sD):
        """Column index of station x/D = sD downstream of the body."""
        return int(round((self.x_c + self.edir * sD * self.D) / self.dx
                         - 0.5)) % self.Nc

    # ---- per-curve grid accessors (single-grid cases fall straight through)
    def y_over_D_for(self, arm):
        """The cross-stream coordinate THIS curve is sampled on."""
        g = (self.arm_grids or {}).get(arm)
        return self.y_over_D if g is None else np.asarray(g['y_over_D'])

    def ix_at_for(self, arm, sD):
        """Column index of station x/D = sD IN THIS CURVE'S OWN array."""
        g = (self.arm_grids or {}).get(arm)
        if g is None:
            return self.ix_at(sD)
        cols = g['cols']
        for k, v in cols.items():
            if abs(float(k) - float(sD)) < 1e-9:
                return int(v)
        raise KeyError(f'{arm}: station x/D = {sD:g} was not accumulated on '
                       f'its grid (has {sorted(float(k) for k in cols)})')

    def extent(self):
        return (self.x_over_D[0], self.x_over_D[-1],
                self.y_over_D[0], self.y_over_D[-1])

    # ---- field reductions -------------------------------------------------
    def mean_field(self, arm, q):
        """<q> time-mean field.  arm='truth' reads the truth accumulator."""
        src = self.truth if arm == 'truth' else self.arms[arm].stats
        key = f's_{q}' if arm == 'truth' else f'arm_s_{q}'
        return np.asarray(src[key], dtype=float)

    def var_field(self, arm, q):
        """<q'q'> = <q^2> - <q>^2, clipped at 0 (producer's convention)."""
        m = self.mean_field(arm, q)
        m2 = self.mean_field(arm, q + '2')
        return np.maximum(m2 - m ** 2, 0.0)

    def rms_field(self, arm, q):
        return np.sqrt(self.var_field(arm, q))

    def reynolds_stress(self, arm, comp):
        """<u'u'>, <v'v'> or <u'v'> from the stored accumulators.

        'uu'/'vv' come from the variance identity; 'uv' needs the s_uv
        cross moment, which only exists from metric v4 onwards
        (2026-08-05). Returns None -- never a fabricated zero -- when the
        run predates it, so callers degrade visibly (L010).

        CONVENTION GATE ADDED 2026-08-07 (convention sweep, F7). <u'v'> is
        invariant to adding a constant to u, so an s_uv accumulated on the
        TOTAL velocity and an s_uv accumulated on the ROTATIONAL one both
        give the right central moment -- PROVIDED s_u is in the same
        convention. One of each leaves

            s_uv/n - <u><v>  =  <u'v'> - U <v>,

        a spurious free-stream term of order U<v> which changes sign
        across the centreline and can dominate and FLIP THE SIGN in the
        wake. tandem_true_closure shipped exactly that pairing (s_u total,
        s_uv rotational) until it was fixed today, and no property of the
        stored arrays reveals it after the fact.

        So the run must now DECLARE the pairing, in meta['uv_convention'].
        A run that does not is refused (None -> visible data gap, L010)
        rather than served a number that may be sign-wrong. Runs written
        before the fix are in that category BY CONSTRUCTION -- their
        <u'v'> is not recoverable without <v> from the same frames, which
        they do store, but reconstructing it is a producer job and is not
        done silently here (L002)."""
        if comp in ('uu', 'vv'):
            return self.var_field(arm, comp[0])
        if comp != 'uv':
            raise ValueError(f'unknown Reynolds component {comp!r}')
        src = self.truth if arm == 'truth' else self.arms[arm].stats
        key = 's_uv' if arm == 'truth' else 'arm_s_uv'
        if key not in getattr(src, 'files', src):
            return None
        conv = (self.meta or {}).get('uv_convention')
        if conv not in ('total', 'rotational'):
            self.notes.append(
                "<u'v'> withheld: this run does not declare "
                "meta['uv_convention'], and an s_uv/s_u convention "
                "mismatch is sign-wrong but invisible in the stored "
                "arrays (convention sweep 2026-08-07, F7)")
            return None
        u_rot = bool((self.meta or {}).get('u_rotational'))
        if (conv == 'rotational') != u_rot:
            self.notes.append(
                f"<u'v'> withheld: s_uv is {conv} while the mean maps are "
                f"{'rotational' if u_rot else 'total'} -- the central "
                f"cross-moment then carries a spurious -U<v> term "
                f"(convention sweep 2026-08-07, F7)")
            return None
        return (np.asarray(src[key], dtype=float)
                - self.mean_field(arm, 'u') * self.mean_field(arm, 'v'))

    def shell(self, arm, which):
        """Shell spectrum with the corner-clamp shell DROPPED.

        which='Z'      enstrophy shells (PRIMARY observable)
        which='E'      raw velocity-transform shells -- DIAGNOSTIC ONLY,
                       inflated up to 17x at Nyquist by the sharp valid
                       window (metrics.py THE E(k) RULING, 2026-08-05).
                       Never plot it without identity_residual().
        which='Z_ap'/'E_ap'  apodized companions (metric v4 runs only)
        """
        src = self.truth if arm == 'truth' else self.arms[arm].stats
        key = f's_{which}' if arm == 'truth' else f'arm_s_{which}'
        if key not in getattr(src, 'files', src):
            return None
        return np.asarray(src[key], dtype=float)[:-1]

    def energy_spectrum(self, arm, apodized=False):
        """E(k) AS REPORTED: Z(k)/k_phys^2 (metrics.py ruling item 2).
        Identity-consistent by construction; inherits only Z's small
        trendless window error instead of E's k^2-amplified one."""
        sZ = self.shell(arm, 'Z_ap' if apodized else 'Z')
        if sZ is None:
            return None
        k = self.k_phys
        out = np.zeros_like(sZ)
        nz = k > 0
        out[nz] = sZ[nz] / k[nz] ** 2
        return out

    def identity_residual(self, arm, apodized=False):
        """(r(k), k_break) for Z = k_phys^2 E. MANDATORY beside any
        figure that shows the raw velocity E(k). Delegates to
        ml_closure.metrics so the definition has exactly one home
        (L009); returns (None, None) if that import is unavailable."""
        sZ = self.shell(arm, 'Z_ap' if apodized else 'Z')
        sE = self.shell(arm, 'E_ap' if apodized else 'E')
        if sZ is None or sE is None:
            return None, None
        try:
            import sys as _s
            from pathlib import Path as _P
            _ml = str(_P(__file__).resolve().parents[2] / 'ml_closure')
            if _ml not in _s.path:
                _s.path.insert(0, _ml)
            import metrics as _M
        except Exception:
            return None, None
        return _M.spectral_identity_residual(sZ, sE, self.k_phys)

    @property
    def k_idx(self):
        return np.arange(len(self.shell('truth', 'Z')))

    @property
    def k_phys(self):
        return 2.0 * np.pi * self.k_idx / self.L_dom

    def ke_per_valid_px(self, shell_vals):
        """Producer's normalisation: shells -> energy per valid pixel."""
        n_val = int(self.meta['n_valid'])
        return np.asarray(shell_vals) / (2.0 * float(self.Nc) ** 2 * n_val)

    # ---- forces -----------------------------------------------------------
    def forces(self, arm):
        """(t, C_D, C_L, U) using the run's stored [t, Fx, Fy, U(t)] rows.

        C_D is projected on the MEASURED flow direction and normalised by the
        INSTANTANEOUS 0.5 U(t)^2 D (protocol [MOD-INLET]).  U(t) is read from
        the stored 4th column -- no hardcoded free-stream (L011: the C3
        hardcoded U=2.0 incident)."""
        if arm == 'truth':
            key = 'truth_fine_forces'
            src = self.arms[self.meta['ref_arm']].stats
            if key not in src or not np.size(src[key]):
                # L010: the reference force is the FINE-state integral and
                # nothing substitutes for it. (The coarse-chi integral is a
                # legitimate MODEL-side proxy -- measured at 1.71x the fine
                # one on this run, not the 50-100x this comment used to
                # claim -- but it is the model's force, not the truth's.)
                raise KeyError(
                    'truth_fine_forces missing/empty -- refusing to '
                    'substitute the coarse-chi integral for the reference '
                    'force (L010)')
            F = np.asarray(src[key], dtype=float)
        else:
            F = np.asarray(self.arms[arm].stats['arm_forces'], dtype=float)
        t, fx, fy = F[:, 0], F[:, 1], F[:, 2]
        U = F[:, 3] if F.shape[1] > 3 else np.full_like(t, np.nan)
        qn = 0.5 * U ** 2 * self.D
        return t, self.edir * fx / qn, fy / qn, U


# --------------------------------------------------------------------------
# real loader
# --------------------------------------------------------------------------
def _read_progress(path):
    if not Path(path).exists():
        return {}
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out = {}
    for c in rows[0]:
        try:
            out[c] = np.array([float(r[c]) for r in rows])
        except (TypeError, ValueError):
            out[c] = np.array([r[c] for r in rows])
    return out


def _real_provenance(arm_dirs):
    """Marking provenance for a tandem/rollout run: real only when the
    arm directories actually resolve and carry a stats.npz. Checked
    against the FILESYSTEM, not against which loader was called
    (2026-08-05 marking incident)."""
    got = [k for k, d in arm_dirs.items() if (Path(d) / 'stats.npz').exists()]
    if got:
        return {'kind': 'real',
                'why': 'stats.npz present for: ' + ','.join(got)}
    return {'kind': 'unverified',
            'why': 'no source directory contains a stats.npz; unproven'}


def load_case(arm_dirs, mask_npz=None, label='', ref_arm='raw',
              L_dom=8.0 * np.pi, cost=None, member=''):
    """arm_dirs: {arm_name: directory}.  Directories that only carry a
    progress.csv (e.g. the twins) are loaded as progress-only arms.

    `member` (H1) names the ensemble member; it is carried onto every
    figure and into the manifest.  It is a NAME, not a switch: no code
    path anywhere in the suite branches on its value."""
    arms, truth, geom, Nc, chi = {}, None, None, None, None
    # LATENT DEFECT FIXED 2026-08-06.  This flag used to be HARD-CODED False
    # with a comment asserting "the tandem accumulator stores TOTAL velocity
    # maps".  Whether the maps are total or rotational is a property of the
    # RUN, and every run records it: the shipped rollout's meta.json says
    # "moment maps s_u,s_u2,s_v,s_v2,s_uv are ROTATIONAL (mean-free)".
    # nd_u() adds the free stream back only when this flag is True, so a
    # rotational run loaded through THIS path would have had every u* panel
    # silently shifted down by U -- the same free-stream-omission class of
    # bug already found twice in this suite (B1's U_min/U reading -52, and
    # the R-arm velocity panels). It is now READ, never assumed (L002/L014).
    meta = {'ref_arm': ref_arm, 'u_rotational': False,
            'member_name': str(member or '')}
    for name, d in arm_dirs.items():
        d = Path(d)
        mj = d / 'meta.json'
        if mj.exists():
            try:
                vc = json.loads(mj.read_text()).get('velocity_convention')
            except (OSError, ValueError):
                vc = None
            if isinstance(vc, str) and 'ROTATIONAL' in vc.upper():
                meta['u_rotational'] = True
        a = Arm(name)
        sp = d / 'stats.npz'
        if sp.exists():
            z = np.load(sp, allow_pickle=True)
            a.stats = {k: z[k] for k in z.files}
        a.prog = _read_progress(d / 'progress.csv')
        pp = d / 'pi_timeseries.npz'
        if pp.exists():
            z = np.load(pp, allow_pickle=True)
            a.pi = {k: z[k] for k in z.files}
        sj = d / 'summary.json'
        if sj.exists():
            a.summary = json.loads(sj.read_text())
        arms[name] = a

    ref = arms[ref_arm]
    geom = tuple(float(v) for v in ref.stats['geom'])
    chi = np.asarray(ref.stats['chi'], dtype=float)
    Nc = chi.shape[0]
    truth = {k[len('truth_'):]: ref.stats[k] for k in ref.stats
             if k.startswith('truth_')}
    meta.update(
        n_valid=int(ref.stats['n_valid']),
        stats_every=int(ref.stats['stats_every']),
        population_stored=str(ref.stats['population']),
        n_frames=int(ref.stats['arm_n']),
        eta_pen=float(ref.stats['eta_pen']),
    )
    meta.update({k: ref.summary.get(k) for k in
                 ('dt', 'n_steps', 'periods', 'T_shed', 't_start',
                  'metric_version', 'scale', 'coarse_n', 'alpha',
                  'delta_les', 'coarse_mask', 'band_convention', 'arm')})

    # masks: the PRODUCTION valid/region masks, exported from the training
    # loader (dataset_piff.RunData), never re-implemented here (L011).
    valid = region = None
    if mask_npz and Path(mask_npz).exists():
        mz = np.load(mask_npz)
        valid = np.asarray(mz['valid'], dtype=bool)
        region = np.asarray(mz['region'], dtype=int)
        meta['region_bounds'] = [float(v) for v in mz['region_bounds']]

    case = Case(label=label or ref_arm, mock=False, geom=geom, Nc=Nc,
                L_dom=L_dom, chi=chi, valid=valid, region=region,
                arms=arms, truth=truth, meta=meta, cost=cost,
                provenance=_real_provenance(arm_dirs))
    _consistency(case)
    if case.mark != 'real':
        print(f'[pp_data] PROVENANCE: {case.mark.upper()} -- '
              f'{case.provenance.get("why")}; figures will be marked')
    return case



def _consistency(case):
    """L003: identities that must hold are CHECKED at load, and the numbers
    are carried onto the figures -- never assumed."""
    c = case.consistency
    Nc, nv = case.Nc, int(case.meta['n_valid'])
    Z = case.shell('truth', 'Z')
    E = case.shell('truth', 'E')

    # (1) valid-mask provenance: independently rebuilt mask vs stored count
    if case.valid is not None:
        c['n_valid_mask'] = int(case.valid.sum())
        c['n_valid_stats'] = nv
        c['mask_matches'] = bool(int(case.valid.sum()) == nv)

    # (2) Parseval on the enstrophy shells vs the stored second moment
    if case.valid is not None and 's_om2' in case.truth:
        lhs = float(np.asarray(case.truth['s_Z']).sum()
                    / (2.0 * Nc ** 2 * nv))
        rhs = 0.5 * float(np.asarray(case.truth['s_om2'])[case.valid].mean())
        c['parseval_Z'] = (lhs, rhs,
                           abs(lhs - rhs) / max(abs(rhs), 1e-300))

    # (3) Z(k) == k_phys^2 E(k) over the LOW-k window where the identity is
    #     physically expected to dominate, plus the MEASURED wavenumber at
    #     which it breaks.  Reporting the median over the whole band would
    #     hide the break behind an average -- the break is the finding.
    kp = case.k_phys
    k = case.k_idx
    sel = (k >= 5) & (k <= 30) & (E > 0)
    if sel.any():
        r = Z[sel] / (kp[sel] ** 2 * E[sel])
        c['Zoverk2E_lowk'] = (float(np.median(r)), float(r.min()),
                              float(r.max()))
    good = (k >= 5) & (E > 0)
    ratio = np.full(len(k), np.nan)
    ratio[good] = Z[good] / (kp[good] ** 2 * E[good])
    c['Zoverk2E_curve'] = ratio
    brk = np.nan
    for i in range(len(k) - 4):
        if k[i] < 5 or not np.isfinite(ratio[i]):
            continue
        w = ratio[i:i + 4]
        if np.all(np.isfinite(w)) and np.all(w < 0.9):
            brk = float(k[i])
            break
    c['k_identity_break'] = brk

    # (4) truth accumulators must agree across arms (same fine trajectory)
    ref = case.meta['ref_arm']
    for a, arm in case.arms.items():
        if a == ref or 'truth_s_Z' not in arm.stats:
            continue
        z0 = np.asarray(case.truth['s_Z'], dtype=float)
        z1 = np.asarray(arm.stats['truth_s_Z'], dtype=float)
        c[f'truth_agree_{a}'] = float(np.linalg.norm(z1 - z0)
                                      / max(np.linalg.norm(z0), 1e-300))


# --------------------------------------------------------------------------
# mock generator
# --------------------------------------------------------------------------
def _spectral_ops(N, L):
    k1 = 2.0 * np.pi * np.fft.fftfreq(N, d=L / N)
    KX, KY = np.meshgrid(k1, k1, indexing='xy')
    K2 = KX ** 2 + KY ** 2
    K2i = np.where(K2 == 0, 1.0, K2)
    return KX, KY, K2, K2i


def _psi_from_omega(om, KX, KY, K2i):
    oh = np.fft.fft2(om)
    ph = -oh / K2i
    ph[0, 0] = 0.0
    psi = np.real(np.fft.ifft2(ph))
    u = np.real(np.fft.ifft2(-1j * KY * ph))
    v = np.real(np.fft.ifft2(1j * KX * ph))
    return psi, u, v


def _ring_index(N):
    ky = np.fft.fftfreq(N) * N
    KY, KX = np.meshgrid(ky, ky, indexing='ij')
    return np.rint(np.sqrt(KX ** 2 + KY ** 2)).astype(int)


def _taper_for(valid, geom_D, dx):
    """Apodized window from the SINGLE SOURCE (ml_closure/metrics.py), not
    a local re-implementation (L011): the mock must exercise the same
    taper the producers use, or it certifies a different fix than the one
    that ships. Falls back to the sharp mask if the import is
    unavailable, and says so by returning a float array either way."""
    try:
        import sys as _s
        from pathlib import Path as _P
        _ml = str(_P(__file__).resolve().parents[2] / 'ml_closure')
        if _ml not in _s.path:
            _s.path.insert(0, _ml)
        import metrics as _M
        return _M.taper_window(valid, _M.taper_width_cells(geom_D, dx))
    except Exception:
        return valid.astype(float)


def _mock_probes(case, sample):
    """S19/S20 velocity-probe bundle in the rig's layout, so C2's full
    variant renders on the mock exactly as it will on the R-arm.

    `sample(tag, pixels)` -> (t, u, v, om) arrays of shape (n_t,) and
    (n_t, n_probe); supplied by the caller because only it can replay the
    synthetic frames. Probe u is TOTAL, matching the rig's convention."""
    spec = [(1., 0.), (2., 0.), (3., 0.), (5., 0.), (8., 0.),
            (1., 1.), (1., -1.), (3., 1.), (3., -1.),
            (5., 1.5), (5., -1.5), (-1.4, 0.), (8., 4.)]
    table, keep = [], []
    for k, (px, py) in enumerate(spec):
        ix = case.ix_at(px)
        iy = int(np.argmin(np.abs(case.y_over_D - py)))
        if not case.valid[iy, ix]:          # dropped, never relocated
            continue
        table.append(dict(xD=px, yD=py, iy=iy, ix=ix,
                          x=float((ix + 0.5) * case.dx),
                          y=float((iy + 0.5) * case.dy)))
        keep.append((iy, ix))
    if not keep:
        return None
    out = {'table': table,
           'probe_iy': np.array([q['iy'] for q in table], dtype=int),
           'probe_ix': np.array([q['ix'] for q in table], dtype=int),
           'xD': np.array([q['xD'] for q in table], dtype=float),
           'yD': np.array([q['yD'] for q in table], dtype=float)}
    for tag in ('truth', 'arm'):
        t, u, v, om = sample(tag, keep)
        out['t'] = np.asarray(t, dtype=float)
        out[f'{tag}_u'] = np.asarray(u, dtype=float)
        out[f'{tag}_v'] = np.asarray(v, dtype=float)
        out[f'{tag}_om'] = np.asarray(om, dtype=float)
    return out


def _mock_grid_study(case, rng):
    """B10 bundle: the same quantities at two extra coarse resolutions.
    Spectra live on the PHYSICAL k axis (L019) because index shells are
    not comparable across grids -- that is the whole point of the
    figure's overlay."""
    out = []
    for Nc in (128, 256, 512):
        nsh = Nc // 2 + 1
        kp = 2.0 * np.pi * np.arange(nsh) / case.L_dom
        # a physically-shaped Z(k) whose dissipation range moves with the
        # grid: coarser grids truncate earlier, which is what B10 shows
        kc = 0.30 * kp[-1]
        with np.errstate(divide='ignore', invalid='ignore'):
            Z = np.where(kp > 0, kp ** (-1.0) * np.exp(-(kp / kc) ** 2), 0.0)
        Z = Z * 1e3
        rec = dict(name=f'mock_{Nc}', Nc=Nc, k_phys=kp, n_stats=400,
                   valid_frac=float(case.valid.mean()),
                   err_rel_median=3.0e-13 * (512 / Nc) ** 2, dt=2.5e-4)
        rec['truth_Z'] = Z
        rec['arm_Z'] = Z * (1.0 + 0.02 * (512 / Nc))
        with np.errstate(divide='ignore', invalid='ignore'):
            rec['truth_E'] = np.where(kp > 0, rec['truth_Z'] / kp ** 2, 0.0)
            rec['arm_E'] = np.where(kp > 0, rec['arm_Z'] / kp ** 2, 0.0)
        out.append(rec)
    return out


def make_mock_case(N=256, L=8.0 * np.pi, n_frames=48, seed=0,
                   arms=('none', 'smag', 'raw', 'ylp75', 'nn')):
    """Synthetic von Karman street with realistic shapes and magnitudes.

    The vorticity field is built from Gaussian-core vortices; psi, u, v come
    from the SAME spectral inversion the solver uses, so u, v, omega are
    mutually consistent (a mock whose fields contradicted each other would
    certify nothing).  Accumulators are then filled with the run's own
    formulas, so the mock exercises the production reduction path (L011 in
    spirit: the mock imitates the artifact, not a re-invention of it)."""
    rng = np.random.default_rng(seed)
    dx = dy = L / N
    x_c = y_c = L / 2.0
    D = 0.05 * L                      # same D/L as the real FPC member
    U0 = 2.0
    geom = (x_c, y_c, dx, dy, D)
    X = (np.arange(N) + 0.5) * dx
    Y = (np.arange(N) + 0.5) * dy
    XX, YY = np.meshgrid(X, Y, indexing='xy')
    KX, KY, K2, K2i = _spectral_ops(N, L)
    kring = _ring_index(N)

    # --- masks: obstacle, upstream cut, outflow sponge -> valid ------------
    r_obst = np.sqrt((XX - x_c) ** 2 + (YY - y_c) ** 2)
    chi = (r_obst <= 0.5 * D).astype(float)
    xod = (X - x_c) / D
    strip = np.zeros((N, N), bool)
    strip[:, xod < -1.4] = True                 # upstream cut
    strip[:, xod > 9.4] = True                  # outflow sponge
    strip[:2, :] = strip[-2:, :] = True
    valid = (~strip) & (r_obst > 0.55 * D)
    yod = (Y - y_c) / D
    # Region map: the PRODUCTION rule, copied formula-for-formula from
    # ml_closure/dataset_piff.RunData (lines 288-300) -- STREAMWISE-ONLY
    # whole columns split by (x - x_c)/D at region_x_bounds_D, NOT a 2D
    # y-banded map. Verified against the shipped production mask
    # e4_valid_region_fpc_const.npz: bounds [-1.5, 1.5, 6.0] and region
    # pixel counts that are exact multiples of 512 (whole columns).
    # The mock must carry the production geometry or the interval labels
    # (pp_style.region_label, G4) would be false on the mock renders.
    b0, b1, b2 = -1.5, 1.5, 6.0
    colreg = np.full(N, 2, dtype=int)
    colreg[(xod >= b0) & (xod < b1)] = 0
    colreg[(xod >= b1) & (xod < b2)] = 1
    reg = np.broadcast_to(colreg[None, :], (N, N)).copy()

    # --- one frame of the street ------------------------------------------
    T_shed = 3.0
    # ALTERNATING-sign spacing: consecutive vortices in the loop have
    # opposite sign, so the same-sign (shedding) wavelength is 2*lam ~ 4.2 D,
    # the classical von Karman value for a circular cylinder.
    lam = 2.1 * D
    def frame(phase, amp=1.0, core=1.0, jitter=0.0, kcut=None):
        om = np.zeros((N, N))
        # phase advects the street by one SHEDDING wavelength (2*lam) per
        # period; it must be taken modulo 1 or the whole street leaves the
        # domain for phase > 1 and the frame silently contains no vortices.
        ph_ = float(phase) % 1.0
        for j in range(20):
            xs_ = x_c + (0.3 + j) * lam + ph_ * 2.0 * lam
            if xs_ > X[-1] - 1.2 * D:
                continue
            sgn = -1.0 if (j % 2) else 1.0
            ys_ = y_c + sgn * 0.42 * D
            a = core * (0.20 + 0.016 * j) * D
            g = amp * sgn * 17.0 * np.exp(-0.045 * j)
            r2 = (XX - xs_) ** 2 + (YY - ys_) ** 2
            om += g * np.exp(-r2 / (2 * a ** 2))
        # separating shear layers off the body shoulders.  SIGN: a WAKE has
        # omega < 0 above the centreline and omega > 0 below (omega = -du/dy
        # for a velocity deficit); the opposite sign would be a jet.
        for sgn in (1.0, -1.0):
            om += -sgn * 5.0 * np.exp(
                -((YY - y_c - sgn * 0.5 * D) ** 2) / (2 * (0.20 * D) ** 2)
                - ((XX - x_c - 0.7 * D) ** 2) / (2 * (1.0 * D) ** 2))
        # mean wake deficit: spreading Gaussian defect, omega = -d(u)/dy
        xr = (XX - x_c) / D
        ramp = 1.0 / (1.0 + np.exp(-(xr - 0.6) / 0.25))
        sig = 0.34 * D * np.sqrt(1.0 + np.maximum(xr, 0.0) / 3.0)
        dU = amp * 0.55 * U0 / (1.0 + np.maximum(xr, 0.0) / 4.0)
        # u = U0 - dU f  =>  omega = -du/dy = -dU (y - y_c)/sig^2 f
        om += -ramp * dU * (YY - y_c) / sig ** 2 \
            * np.exp(-((YY - y_c) ** 2) / (2 * sig ** 2))
        if jitter:
            n = rng.standard_normal((N, N))
            nh = np.fft.fft2(n)
            kk = np.sqrt(K2)
            nh *= np.where(kk > 0, 1.0 / np.where(kk > 0, kk, 1.0) ** 2, 0.0)
            om += jitter * np.real(np.fft.ifft2(nh)) / \
                max(np.std(np.real(np.fft.ifft2(nh))), 1e-12)
        if kcut is not None:            # arm-specific spectral damping
            oh = np.fft.fft2(om)
            oh *= 1.0 / (1.0 + (kring / kcut) ** 4)
            om = np.real(np.fft.ifft2(oh))
        om *= (1.0 - chi)
        return om

    # arm distortions: (amplitude, core inflation, phase lag, jitter, k-cut)
    dist = {
        'truth': (1.00, 1.00, 0.00, 0.35, None),
        'none': (0.72, 1.55, 0.16, 0.55, 26.0),   # too diffuse, too noisy
        'smag': (0.80, 1.35, 0.09, 0.20, 34.0),   # over-damped
        'raw': (0.99, 1.02, 0.01, 0.36, None),    # closure ceiling
        'ylp75': (0.97, 1.05, 0.02, 0.38, 110.0),
        'nn': (0.93, 1.12, 0.05, 0.33, 60.0),
    }
    names = ('truth',) + tuple(arms)
    acc = {a: {k: np.zeros((N, N)) for k in
               ('u', 'u2', 'v', 'v2', 'uv', 'om', 'om2')} for a in names}
    for a in names:
        for _k in ('E', 'Z', 'E_ap', 'Z_ap'):
            acc[a][_k] = np.zeros(N)
    # apodized window (metric v4 E(k) ruling): the mock exercises the FIX
    # as well as the artifact, so the identity-residual panel has both
    # channels to compare on synthetic data before any real run exists.
    _tap = _taper_for(valid, geom_D=D, dx=L / N)
    phases = np.linspace(0.0, 3.0, n_frames, endpoint=False)
    last = {}
    for a in names:
        amp, core, lag, jit, kc = dist[a]
        for ph in phases:
            om = frame(ph - lag, amp, core, jit, kc)
            psi, ur, vr = _psi_from_omega(om, KX, KY, K2i)
            u, v = U0 + ur, vr
            acc[a]['u'] += u
            acc[a]['u2'] += u ** 2
            acc[a]['v'] += v
            acc[a]['v2'] += v ** 2
            acc[a]['uv'] += u * v
            acc[a]['om'] += om
            acc[a]['om2'] += om ** 2
            # shells: UNNORMALIZED fft2 of the VALID-ZEROED field, ring-summed
            # -- the run's accumulator, incl. the corner clamp into shell N-1.
            # Z from the masked vorticity; E from the masked ROTATIONAL
            # velocity (mean-flow DC excluded, review item M4), i.e. TWO
            # separate transforms.  Consequence, which the mock deliberately
            # reproduces because the real run shows it too: masking does not
            # commute with the inverse Laplacian, so Z = k_phys^2 E holds
            # only while the physical signal dominates and departs at high k.
            # The mock must NOT be made to satisfy the identity everywhere --
            # a mock that is cleaner than the artifact would certify a
            # diagnostic the real data cannot support (L011).
            p2z = np.abs(np.fft.fft2(om * valid)) ** 2
            p2e = (np.abs(np.fft.fft2(ur * valid)) ** 2
                   + np.abs(np.fft.fft2(vr * valid)) ** 2)
            p2z_a = np.abs(np.fft.fft2(om * _tap)) ** 2
            p2e_a = (np.abs(np.fft.fft2(ur * _tap)) ** 2
                     + np.abs(np.fft.fft2(vr * _tap)) ** 2)
            for key, w in (('Z', p2z), ('E', p2e),
                           ('Z_ap', p2z_a), ('E_ap', p2e_a)):
                acc[a][key] += np.bincount(np.minimum(kring, N - 1).ravel(),
                                           weights=w.ravel(),
                                           minlength=N)[:N]
        for k in acc[a]:
            acc[a][k] /= float(n_frames)
        last[a] = frame(phases[-1] - dist[a][2], *dist[a][:1] + dist[a][1:2]
                        + dist[a][3:])

    # --- forces: C_D mean + shedding oscillation, C_L sinusoid ------------
    n_steps = 12000
    tt = 45.09 + np.arange(n_steps) * (3.0 * T_shed / n_steps)
    St = 0.2
    f_shed = St * U0 / D
    q = 0.5 * U0 ** 2 * D
    forces = {}
    cd_mean = {'truth': 1.42, 'none': 1.08, 'smag': 1.26, 'raw': 1.41,
               'ylp75': 1.38, 'nn': 1.35}
    cl_rms = {'truth': 0.52, 'none': 0.28, 'smag': 0.36, 'raw': 0.51,
              'ylp75': 0.48, 'nn': 0.45}
    for a in names:
        ph = 2 * np.pi * f_shed * (tt - tt[0]) - dist[a][2] * 2 * np.pi
        cd = cd_mean[a] * (1 + 0.05 * np.sin(2 * ph)) \
            + 0.01 * rng.standard_normal(n_steps)
        cl = cl_rms[a] * np.sqrt(2) * np.sin(ph) \
            + 0.02 * rng.standard_normal(n_steps)
        forces[a] = np.column_stack([tt, cd * q, cl * q,
                                     np.full(n_steps, U0)])

    # --- per-step tracking metrics ----------------------------------------
    nm = 451
    tm = np.linspace(tt[0], tt[-1], nm)
    tau = (tm - tm[0]) / T_shed
    prog = {}
    decay = {'none': 1.2, 'smag': 1.7, 'raw': 6.0, 'ylp75': 4.4, 'nn': 2.8}
    for a in arms:
        c0 = np.exp(-(tau / decay[a]) ** 1.7)
        p = {'t': tm, 'corr': c0, 'rel': np.sqrt(np.maximum(2 * (1 - c0), 0))
             * (0.75 + 0.25 * tau / max(tau[-1], 1e-9)),
             'corr_anom': c0 * 0.995}
        for kb, sc in (('k25', 1.25), ('k50', 1.1), ('k100', 0.95),
                       ('k100_240', 0.55), ('k240_nyq', 0.35)):
            p[f'corr_{kb}'] = np.clip(c0 ** (1.0 / sc), -1, 1)
            p[f'rel_{kb}'] = p['rel'] / sc
            p[f'zb_{kb}'] = 1.0 + (1.0 - c0) * (0.6 if 'nyq' not in kb else -0.3)
            p[f'bandfrac_{kb}'] = np.full(nm, {'k25': 0.48, 'k50': 0.62,
                                               'k100': 0.76, 'k100_240': 0.22,
                                               'k240_nyq': 4e-4}[kb])
        p['zb_ratio'] = p['zb_k240_nyq']
        p['pi_rms'] = 1.98 * np.ones(nm)
        p['pi_rms'][-1] = np.nan          # exercise the L016 guard
        p['step'] = np.linspace(0, n_steps, nm)
        prog[a] = p
    twin = {'t': tm, 'corr': 1.0 - 1e-9 * np.exp(tau * 4),
            'rel': 1e-9 * np.exp(tau * 4.2), 'corr_anom': 1.0 - 1e-9,
            'step': np.linspace(0, n_steps, nm)}

    # --- Pi scalars / probes / shell spectrum -----------------------------
    pi_t = np.linspace(tt[0], tt[-1], 4000)
    pis = {}
    for a in arms:
        sc = {'none': 0.0, 'smag': 0.6, 'raw': 1.0, 'ylp75': 0.95,
              'nn': 0.85}[a]
        rms = 1.98 * sc * (1 + 0.04 * np.sin(2 * np.pi * f_shed
                                             * (pi_t - pi_t[0])))
        ompi = -0.136 * sc * (1 + 0.08 * np.sin(2 * np.pi * f_shed
                                                * (pi_t - pi_t[0]) + 0.4))
        npsi = 4.4e-3 * sc * (1 + 0.15 * np.sin(2 * np.pi * f_shed
                                                * (pi_t - pi_t[0]) + 1.1))
        pis[a] = {'scal': np.column_stack([pi_t, rms, ompi, npsi]),
                  'scal_cols': np.array(['t', 'rms_valid', 'omPi_valid',
                                         'negpsiPi_valid'])}
        piy, pix, prg = [], [], []
        for r in (0, 1, 2):
            yy, xx = np.where((reg == r) & valid)
            take = np.linspace(0, len(yy) - 1, 8).astype(int)
            piy += list(yy[take]); pix += list(xx[take]); prg += [r] * 8
        amp_r = np.array([3.0, 1.4, 0.35])[np.array(prg)]
        ph_r = rng.uniform(0, 2 * np.pi, 24)
        pis[a]['probes'] = (
            sc * amp_r[None, :]
            * np.sin(2 * np.pi * f_shed * (pi_t - pi_t[0])[:, None]
                     + ph_r[None, :])
            + 0.15 * sc * rng.standard_normal((len(pi_t), 24))).astype(
                np.float32)
        pis[a]['probe_iy'] = np.array(piy)
        pis[a]['probe_ix'] = np.array(pix)
        pis[a]['probe_region'] = np.array(prg)
        kk = np.arange(N) + 1.0
        spec = (sc ** 2) * 1e6 * kk ** -1.4 * np.exp(-(kk / 150.) ** 3)
        pis[a]['spec_every10'] = np.tile(
            spec, (400, 1)).astype(np.float32) * (
                1 + 0.05 * rng.standard_normal((400, N, )))

    # --- assemble Arms -----------------------------------------------------
    A = {}
    for a in arms:
        st = {f'arm_s_{k}': acc[a][k] for k in
              ('u', 'u2', 'v', 'v2', 'uv', 'om', 'om2')}
        for _k in ('E', 'Z', 'E_ap', 'Z_ap'):
            st[f'arm_s_{_k}'] = acc[a][_k]
        st['arm_n'] = np.int64(n_frames)
        st['arm_forces'] = forces[a]
        st.update({f'truth_s_{k}': acc['truth'][k] for k in
                   ('u', 'u2', 'v', 'v2', 'uv', 'om', 'om2')})
        for _k in ('E', 'Z', 'E_ap', 'Z_ap'):
            st[f'truth_s_{_k}'] = acc['truth'][_k]
        st['truth_n'] = np.int64(n_frames)
        st['truth_fine_forces'] = forces['truth']
        st['chi'] = chi
        st['geom'] = np.array(geom)
        st['eta_pen'] = np.float64(3.125e-4)
        st['stats_every'] = np.int64(10)
        st['n_valid'] = np.int64(valid.sum())
        st['population'] = np.array(
            'spectra valid-masked (m^2=m); fields full coarse')
        A[a] = Arm(a, stats=st, prog=prog[a], pi=pis[a],
                   summary={'dt': 2.5e-4, 'n_steps': n_steps, 'periods': 3.0,
                            'T_shed': T_shed, 't_start': float(tt[0]),
                            'metric_version': 4, 'scale': 4, 'coarse_n': N,
                            'arm': a})
    A['twin'] = Arm('twin', prog=twin,
                    summary={'kind': 'intrinsic_twin', 'eps': 1e-8})

    meta = dict(ref_arm='raw', n_valid=int(valid.sum()), stats_every=10,
                population_stored='spectra valid-masked (m^2=m); '
                                  'fields full coarse',
                n_frames=n_frames, eta_pen=3.125e-4, dt=2.5e-4,
                n_steps=n_steps, periods=3.0, T_shed=T_shed,
                t_start=float(tt[0]), metric_version=4, scale=4, coarse_n=N,
                alpha=1.5, delta_les=2.0, coarse_mask='raster', arm='raw',
                # H2: the mock accumulates TOTAL velocity (U0 + rotational),
                # so u* = u/U with no free-stream re-addition; H1: it is its
                # own named "member" so nothing downstream has to special-case
                # the mock to find one.
                u_rotational=False, member_name='MOCK', U_mean=U0,
                region_bounds=[b0, b1, b2],
                band_convention={'k_nyq': N // 2, 'k_dealias': 0.94 * N // 2,
                                 'injection_dealias': False})
    truth = {k[len('truth_'):]: A['raw'].stats[k] for k in A['raw'].stats
             if k.startswith('truth_')}

    case = Case(label='MOCK synthetic von Karman street', mock=True,
                geom=geom, Nc=N, L_dom=L, chi=chi, valid=valid, region=reg,
                arms=A, truth=truth, meta=meta)
    case.provenance = {'kind': 'mock',
                       'why': 'make_mock_case: synthetic von Karman street'}
    case.apriori = _mock_apriori(case, acc, valid, reg, rng, arms)
    case.cost = _mock_cost()
    case.instantaneous = {a: last[a] for a in names}
    # the snapshot's TIME, in the rig's own layout, so the mock exercises
    # B9's "Instantaneous vorticity, T = ..." title rather than silently
    # falling back to the untimed variant (the mock exists to certify the
    # code path that later renders results).
    case.instantaneous['frames'] = [
        {'t': float(tt[0] + phases[-1] * T_shed), 'step': n_steps}]

    # S19/S20 velocity probes + S17 grid study: replay the synthetic
    # frames at the probe pixels (only the caller can do this -- `frame`
    # and the phase list are locals here).
    def _sample(tag, pixels):
        src = 'raw' if tag == 'arm' else 'truth'
        amp, core, lag, jit, kc = dist[src]
        ts, us, vs, oms = [], [], [], []
        for i, ph in enumerate(phases):
            om = frame(ph - lag, amp, core, jit, kc)
            _, ur, vr = _psi_from_omega(om, KX, KY, K2i)
            # phases run 0..3 shedding periods; map to real time
            ts.append(float(tt[0] + ph * T_shed))
            us.append([U0 + ur[iy, ix] for (iy, ix) in pixels])
            vs.append([vr[iy, ix] for (iy, ix) in pixels])
            oms.append([om[iy, ix] for (iy, ix) in pixels])
        return np.array(ts), np.array(us), np.array(vs), np.array(oms)

    case.probes = _mock_probes(case, _sample)
    if case.probes:
        A[case.meta['ref_arm']].pi.update(case.probes)
    case.grid_study = _mock_grid_study(case, rng)
    _consistency(case)
    return case


def _mock_apriori(case, acc, valid, reg, rng, arms):
    """The a-priori bundle: everything the protocol's 3.1 battery needs.

    THIS DICT IS THE CONTRACT an NN a-priori evaluation must fill for the
    3.1 figures to render on real data.  Keys and shapes are exactly what
    pp_apriori.py consumes."""
    N = case.Nc
    stations = [1.06, 1.54, 2.02]
    yoD = case.y_over_D
    names = ('truth',) + tuple(arms)
    # true Pi built from the truth field: forward cascade in the shear layers
    # with backscatter lobes in the formation region (physically shaped, and
    # sign-structured so the shear-layer sign diagnostic has something to see)
    om_t = acc['truth']['om']
    XX = case.x_over_D[None, :] * np.ones((N, 1))
    YY = case.y_over_D[:, None] * np.ones((1, N))
    shear = np.exp(-((np.abs(YY) - 0.5) ** 2) / (2 * 0.28 ** 2)
                   - ((XX - 0.9) ** 2) / (2 * 1.1 ** 2))
    back = np.exp(-((np.abs(YY) - 0.15) ** 2) / (2 * 0.25 ** 2)
                  - ((XX - 2.4) ** 2) / (2 * 0.8 ** 2))
    pi_true = 2.4 * shear * np.sign(YY) - 0.9 * back * np.sign(YY)
    pi_true = pi_true * (1.0 - case.chi)
    psi_t, _, _ = _psi_from_omega(om_t, *_spectral_ops(N, case.L_dom)[:2],
                                  _spectral_ops(N, case.L_dom)[3])

    gains = {'truth': (1.0, 0.0, 0.0), 'none': (0.0, 0.0, 0.0),
             'smag': (0.55, 0.0, -1.0), 'raw': (1.0, 0.0, 0.0),
             'ylp75': (0.95, 0.03, 0.0), 'nn': (0.88, 0.10, 0.0)}
    # 'nFU-like' failure demo: sign-flipped shear-layer response (KPC24)
    gains['smag'] = (0.55, 0.05, 0.0)
    gains['nn'] = (0.88, 0.10, 0.0)
    prof, scat, rho, transfer = {}, {}, {}, {'k': case.k_idx}
    kring = _ring_index(N)
    for a in names:
        g, noise, flip = gains[a]
        p = g * pi_true
        if flip:                     # shear-layer sign inversion
            p = p - 2 * g * 2.4 * shear * np.sign(YY)
        if noise:
            p = p + noise * np.std(pi_true) * rng.standard_normal((N, N))
        p *= (1.0 - case.chi)
        eps = -om_t * p              # enstrophy-transfer density
        prof[a] = {
            'Pi': np.array([p[:, case.ix_at(s)] for s in stations]),
            'omPi': np.array([(om_t * p)[:, case.ix_at(s)] for s in stations]),
            'negpsiPi': np.array([(-psi_t * p)[:, case.ix_at(s)]
                                  for s in stations]),
            'eps': np.array([eps[:, case.ix_at(s)] for s in stations]),
            'eps_neg': np.array([(0.5 * (eps - np.abs(eps)))[:, case.ix_at(s)]
                                 for s in stations]),
        }
        idx = np.where(valid.ravel())[0]
        take = rng.choice(idx, size=6000, replace=False)
        scat[a] = (pi_true.ravel()[take], p.ravel()[take])
        # rho is keyed by REGION ID, never by a region nickname: the labels
        # are built from the run's own bounds at render time
        # (pp_style.region_label, G4).
        rho[a] = {}
        for rid in (0, 1, 2):
            m = (reg == rid) & valid
            x1, x2 = pi_true[m], p[m]
            if x2.std() < 1e-14:
                rho[a][rid] = np.nan
            else:
                rho[a][rid] = float(np.corrcoef(x1, x2)[0, 1])
        m = valid
        rho[a]['all'] = (np.nan if p[m].std() < 1e-14 else
                         float(np.corrcoef(pi_true[m], p[m])[0, 1]))
        # transfer spectra on the VALID-ZEROED fields (L001/L013)
        oh = np.fft.fft2(om_t * valid)
        ph = np.fft.fft2(p * valid)
        psh = np.fft.fft2(psi_t * valid)
        tz = np.bincount(np.minimum(kring, N - 1).ravel(),
                         weights=np.real(np.conj(oh) * ph).ravel(),
                         minlength=N)[:N]
        te = np.bincount(np.minimum(kring, N - 1).ravel(),
                         weights=(-np.real(np.conj(psh) * ph)).ravel(),
                         minlength=N)[:N]
        transfer[a] = {'T_Z': tz[:len(case.k_idx)],
                       'T_E': te[:len(case.k_idx)]}
    # A7 robustness-to-noise: same battery at two input-noise levels
    noise_levels = [0.0, 0.05, 0.10]
    noise = {}
    for s in noise_levels:
        noise[s] = {}
        for a in ('nn', 'smag'):
            g = gains[a][0] * (1 - 0.8 * s)
            p = g * pi_true + s * 3.0 * np.std(pi_true) \
                * rng.standard_normal((N, N))
            noise[s][a] = np.array([p[:, case.ix_at(st)] for st in stations])
    # A8 overfitting check
    ep = np.arange(1, 61)
    training = {'epoch': ep,
                'train_rho': 0.93 * (1 - np.exp(-ep / 8.0)) + 0.03,
                'val_rho': 0.88 * (1 - np.exp(-ep / 9.0)) + 0.02
                - 0.0012 * np.maximum(ep - 35, 0),
                'train_loss': 0.42 * np.exp(-ep / 12.0) + 0.035,
                'val_loss': 0.44 * np.exp(-ep / 13.0) + 0.055
                + 0.0009 * np.maximum(ep - 35, 0)}
    return {'stations': stations, 'y_over_D': yoD, 'profiles': prof,
            'scatter': scat, 'rho': rho, 'transfer': transfer,
            'noise': noise, 'noise_levels': noise_levels,
            'training': training, 'pi_true_field': pi_true,
            'population': 'valid mask (m^2 = m); station columns full height'}


def _mock_cost():
    """Protocol 3.4 cost table rows (mock numbers, realistic ratios)."""
    return {'rows': [
        # model, grid, wall-time per t-unit [s], NN share [s], node-h per t
        ('fine DNS (truth)', '2048^2', 512.0, 0.0, 0.142),
        ('coarse, no model', '512^2', 8.4, 0.0, 0.0023),
        ('coarse + Smagorinsky', '512^2', 9.1, 0.0, 0.0025),
        ('coarse + NN closure', '512^2', 12.6, 3.9, 0.0035),
        ('coarse + NN closure', '1024^2', 47.0, 14.1, 0.0131),
    ], 'punchline': ('NN on 512^2 reaches the accuracy of no-model on '
                     '1024^2 at 3.7x lower cost')}
