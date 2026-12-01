"""j4_sf_entry.py -- S-fit's child entry (TO_LANE_057 section 3, TO_LANE_058 section 2 fact 4).  New file; no existing
file is edited.  S-cheap's child (j4_sc.run_child) and S-c5's child (j4_sc5.run_child) run UNCHANGED as code; only their
stencil-name lists are extended IN MEMORY, in this process, before their own main() is called:
  j4_sc.STENCILS    += R-1, C-2     one weight set, 'max' scaling (A-L1's form): j4_sc.load_stencil (j4_model.load_w)
  j4_sc5.STENCILS5  += C-1          S-norm scaling, one weight set: j4_sc5.load_stencil5 (sha256 guard SHA['C-1'])
  j4_sc5.NB['C-1'] = 1, j4_sc5.SHA['C-1'] = C1_SHA
(the same move as d1_score.with_roles for j4_common.role_of).  Before S-cheap's child starts, the file is guarded here:
  C-2  sha256 == C2_SHA (CF2's file on ORCD, read 1 Dec 2026; while it is None every C-2 run is refused)
  R-1  sha256 == the sha256 that S-fit's own fit step wrote into <cf>/done/r1_fit.json (ok true); else refused
  C-1  j4_sc5.load_stencil5's own guard against SHA['C-1'] = C1_SHA (confirmed on ORCD 1 Dec 2026)
Exit 2 on a refused file (the children's own code for that case).
    python j4_sf_entry.py sc  run --stencil R-1|C-2 --cf DIR  <hn_inloop's run arguments>      (S-cheap's child)
    python j4_sf_entry.py sc5 run --stencil C-1 --cf2 DIR    <hn_inloop's run arguments>      (S-c5's child)
F1T3 (TO_LANE_061 section 1): R-1 under S-stop's variant T3, through S-stop's child (j4_ss.run_child: its wrappers of
eq_passes.install_corr, unchanged, around S-cheap's child, unchanged).  j4_ss.parser's --stencil choices are extended
by R-1 IN MEMORY (j4_ss.py is not edited); R-1 is guarded as above; only variant T3 is accepted here:
    python j4_sf_entry.py ss  run --stencil R-1 --cf DIR --child sc --variant T3 [--check] <hn_inloop's run arguments>"""
import argparse
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_sc as SC  # noqa: E402  (no jax at import)
import j4_sc5 as SC5  # noqa: E402  (no jax at import)

R1, C1, C2 = "R-1", "C-1", "C-2"
SC_NEW = (R1, C2)                                        # S-cheap's child: one weight set, 'max' scaling
SC5_NEW = (C1,)                                          # S-c5's child: S-norm scaling, one weight set
CHILD = {R1: "sc", C2: "sc", C1: "sc5"}
SS_NEW = (R1,)                                           # S-stop's child (j4_ss): R-1 only
SS_VARIANTS = ("T3",)                                    # F1T3: S-stop's T3 only

# ---- the sha256 of CF2's files on ORCD (TO_LANE_058 section 2, fact 4).  The job refuses any other file.
C1_SHA = "c5e4cd96db19082d6d1c4b6bac76ea10a3b2cd44dd7adae5651a3a7802ee5abd"
C1_SHA_SOURCE = ("sha256sum $NIGHT/af/cf2/W/C-1.npz on ORCD, 1 Dec 2026 ~12:10 EST (= the laptop copy "
                 "Downloads/HERMES_Sc5_facts_20261201/cf2_W/C-1.npz, FROM_LANE_074 fact 4)")
C1_SHA_CONFIRMED_ON_ORCD = True
# ORCD FACT 1: sha256 of $NIGHT/af/cf2/W/C-2.npz (4,196 bytes, Dec 1 03:38), read on ORCD 1 Dec 2026.
C2_SHA = "81dc0cff9d806223fdf3101f0552bf6bac9ecbb3ec6fc66d1d7859a0059712ff"
C2_SHA_SOURCE = "sha256sum $NIGHT/af/cf2/W/C-2.npz on ORCD, 1 Dec 2026 ~12:10 EST"

R1_FIT_RECORD = os.path.join("done", "r1_fit.json")     # under R-1's folder (= the --cf of R-1's runs = NIGHT/sfit)


def say(m):
    print("[j4_sf_entry] %s" % m, flush=True)


def extend():
    """the two children's name lists, extended in THIS process (idempotent)"""
    for n in SC_NEW:
        if n not in SC.STENCILS:
            SC.STENCILS = SC.STENCILS + (n,)
    for n in SC5_NEW:
        if n not in SC5.STENCILS5:
            SC5.STENCILS5 = SC5.STENCILS5 + (n,)
    SC5.NB[C1] = 1
    SC5.SHA[C1] = C1_SHA


def r1_sha(cf):
    """the sha256 S-fit's fit step recorded for R-1 (None when the fit step has not passed)"""
    try:
        with open(os.path.join(cf, R1_FIT_RECORD)) as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None
    return rec.get("r1_sha256") if rec.get("ok") is True else None


def want_sha(stencil, cf):
    if stencil == C2:
        return C2_SHA
    if stencil == R1:
        return r1_sha(cf)
    return None


def guard_sc(stencil, cf):
    """S-cheap's child: the file of R-1 / C-2 must be the pinned one (exit 2); LADDER / A-L1 / LIN5 are not this job's"""
    if stencil not in SC_NEW:
        return None
    p = os.path.join(cf, "W", "%s.npz" % stencil)
    sha = SC.sha256(p) if os.path.exists(p) else None
    want = want_sha(stencil, cf)
    if not want or sha != want:
        say("STOP: %s has sha256 %s; S-fit requires %s (%s)" % (
            p, sha, want, "C2_SHA" if stencil == C2 else "the sha256 of S-fit's fit record %s" % R1_FIT_RECORD))
        raise SystemExit(2)
    return sha


def ss_parser(SS):
    """j4_ss.parser with R-1 added to its --stencil choices (in memory; the original is returned for restoring)"""
    orig = SS.parser

    def parser():
        ap = orig()
        for act in ap._actions:
            if act.dest == "stencil" and act.choices is not None:
                act.choices = tuple(act.choices) + tuple(x for x in SS_NEW if x not in act.choices)
        return ap
    return orig, parser


def ss_main(rest):
    """S-stop's child with R-1: guards, then j4_ss.main (its run_child -> S-cheap's run_child) unchanged"""
    import j4_ss as SS
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--stencil")
    p.add_argument("--cf")
    p.add_argument("--variant")
    p.add_argument("--child")
    k, _ = p.parse_known_args(rest)
    if k.stencil not in SS_NEW:
        raise SystemExit("j4_sf_entry: S-stop's child runs %s only here, not %r" % (list(SS_NEW), k.stencil))
    if k.variant not in SS_VARIANTS:
        raise SystemExit("j4_sf_entry: S-stop's child runs variant %s only here, not %r" % (list(SS_VARIANTS), k.variant))
    if k.child != "sc":
        raise SystemExit("j4_sf_entry: S-stop's child needs --child sc")
    guard_sc(k.stencil, k.cf or "")
    orig, SS.parser = ss_parser(SS)
    try:
        return SS.main(rest)
    finally:
        SS.parser = orig


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("sc", "sc5", "ss"):
        raise SystemExit("j4_sf_entry: the first argument is the child: sc | sc5 | ss")
    kind, rest = argv[0], argv[1:]
    extend()
    if kind == "ss":
        return ss_main(rest)
    if kind == "sc":
        p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        p.add_argument("--stencil")
        p.add_argument("--cf")
        k, _ = p.parse_known_args(rest)
        if k.stencil == C1:
            raise SystemExit("j4_sf_entry: C-1 runs through S-c5's child (sc5), not S-cheap's")
        guard_sc(k.stencil, k.cf or "")
        return SC.main(rest)
    return SC5.main(rest)


if __name__ == "__main__":
    sys.exit(main())
