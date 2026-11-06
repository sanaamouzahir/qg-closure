"""spc.py -- the HEATER arms with the smooth positivity treatment inside the combined 3-D job (combined_3d/PLAN.md;
spec experiments/S5_3d/spec/SMOOTH_POSITIVITY_HEATERS_spec.md v1 "Then"; smooth_positivity/PLAN.md section 6).
Run ONLY when the stage-1 validation (smooth_positivity, spv.slurm) gave PASS.

The full job's code of THIS tree (smooth_flux_cmp/code/sfc.py: 2ad0550d = smooth local wave speed, or 67a570ea =
frozen alpha0; one tree per flux variant) is wrapped in-process, never edited:
  - sfc.install_smooth_flux (the ref stage with verify, and every campaign process through sfc.apply_smooth) -> the
    original flux patch, THEN spos.install(sigma = spos.SIGMA = 0.5): every method and the reference of every process
    see the same f; the reference record's fingerprint (|f(u0)|, |J f| at the warmed start, tol 1e-12) is taken with
    both patches, so a process without the treatment is refused by sfc's own check;
  - the record's install entry and every row carry the treatment (row['smooth_positivity']: sigma, rule, installed);
  - the scope is the two heaters (H1_64, Q1a_64): foc's case registries are cut in memory to them.
Everything else (arms, competitors, searches, records, last fields, references, retimes, report) is sfc / foc / hfa /
sfc_report unchanged.  Commands: sfc.py's (plan, ref, arms, ark3, cmp, retime) + report (sfc_report.py's options) +
caselist (no jax: '<case> <window> <rungs>' per line, for the chain stage script).
    <jax py> -B spc.py <command and options>"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
for _d in (os.path.join(S5, "smooth_positivity", "code"), os.path.join(S5, "smooth_flux_cmp", "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import sfc as S  # noqa: E402  (foc -> lowq -> hfa ... before any jax; no jax here)
import spos as SP  # noqa: E402

F, H = S.F, S.H
HEATERS = ("H1_64", "Q1a_64")
SIGMA = SP.SIGMA
FLUX_VARIANT = "soft" if hasattr(S, "soft_flux") else ("lf0" if hasattr(S, "lf_flux") else None)
_ORIG = {}


def scope():
    """cut foc's case registries to the heaters (in memory, idempotent)"""
    for reg in (F.ALL, F.LOWQ, F.HIGHQ, F.PART_OF):
        for k in [k for k in reg if k not in HEATERS]:
            reg.pop(k)
    if sorted(F.ALL) != sorted(HEATERS):
        raise S.Refused("scope: foc's cases are %s, not the heaters" % sorted(F.ALL))


def install_x(case, jax, jnp, param, u_at, verify=True):
    """the full job's flux patch, then the smooth positivity treatment (one sigma for every process)"""
    if case.name not in HEATERS:
        raise S.Refused("%s: the smooth positivity arms run the heaters only" % case.name)
    info = _ORIG["install"](case, jax, jnp, param, u_at, verify)
    pinfo = SP.install(case, jax, jnp, SIGMA, u_at=u_at if verify else None)
    case.spos = dict(sigma=SIGMA, sigma_repr=repr(SIGMA), rule=SP.RULE, floor_ratio=pinfo["floor_ratio"])
    return dict(info, smooth_positivity=pinfo)


def one_run_x(case, sname, M, N, mon, rel, extra):
    row, kind = _ORIG["one_run"](case, sname, M, N, mon, rel, extra)
    row["smooth_positivity"] = dict(getattr(case, "spos", None) or {}, installed=SP.installed_sigma(case),
                                    flux_variant=FLUX_VARIANT)
    return row, kind


def patch_x(out):
    _ORIG["patch"](out)
    if "one_run" not in _ORIG:
        _ORIG["one_run"] = H.one_run
        H.one_run = one_run_x


def wire():
    if _ORIG:
        return
    if FLUX_VARIANT is None:
        raise S.Refused("sfc.py of this tree has neither soft_flux nor lf_flux")
    scope()
    _ORIG.update(install=S.install_smooth_flux, patch=S.patch)
    S.install_smooth_flux = install_x
    S.patch = patch_x


def caselist():
    for c in F.ALL:
        print("%s %d %s" % (c, F.win_of(c), ",".join(str(n) for n in F.ALL[c]["rungs"])))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        wire()
        if argv and argv[0] == "caselist":
            return caselist()
        if argv and argv[0] == "report":
            import sfc_report as SR
            return SR.main(argv[1:])
        return S.main(argv)
    except (S.Refused, SP.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
