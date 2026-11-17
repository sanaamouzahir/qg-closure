"""p2d.cli -- one subcommand per protocol / converter (python -B run.py <subcommand> --config C [--set k=v ...]
[--dry-run]).  Exit 0 ok; 1 a task failed / a check failed; 2 refused (missing or ambiguous configuration); 4 the P5
pre-check found the floor not reachable (report to main)."""
import argparse
import sys

from . import config as C
from . import stages as ST

# Phase B order (ruling 3): converters, then the same-state campaign (D1-D6, D15), then variants / 128^3 / retrains
COMMANDS = [
    # converters (no run)
    ("convert-wp16", "D1, D9, D10 from the 16 Nov work-precision records", ST.convert_wp16),
    ("convert-records-ustar", "D3 on the stored NN2 records (CPU job)", ST.convert_records_ustar),
    ("p13", "D12 NN2 input statistics per record (CPU job, no runs)", ST.p13),
    ("p14", "D13 training cost (data runs re-priced; stages x c_fb)", ST.p14),
    ("p15", "D14 checkpoint scores (selection logs; optional il2_select scoring)", ST.p15),
    # same-state campaign
    ("p5-precheck", "ruling 2: the 3e-13 nu floor tested on ONE step (run before P5)", ST.p5_precheck),
    ("p2-selfcheck", "P2: 20-step bit identity with and without shadow attempts", ST.p2_selfcheck),
    ("same-state", "P1-P7 + P16 state saving in one reference campaign (protocols.same_state.include)", None),
    ("p1", "P1 reference trajectories (HERM, HERMES), record-only extras", None),
    ("p2", "P2 same-state shadow attempts (R-std)", None),
    ("p3", "P3 = P2 with R-acc for the configured variants", None),
    ("p4", "P4 Newton u*, e_k of every iterate, half steps", None),
    ("p5", "P5 floor-only attempts (needs p5-precheck)", None),
    ("p6", "P6 Fourier shells (with P4)", None),
    ("p7", "P7 update-history singular values", None),
    ("p16-save", "P16 saved states of the paired trajectories", None),
    ("p16", "P16 divergence table from the saved states (CPU)", ST.p16),
    # variants, 128^3, retrains
    ("p8", "P8 128^3 (HERM reference, HERMES128 shadows, P4/P6, one HERMES trajectory)", ST.p8),
    ("p9-fit", "P9 omegaML and kNN fits (CPU)", ST.p9_fit),
    ("p9-retrain", "P9 N2lin / noDt retrains (il_train2 recipe)", ST.p9_retrain),
    ("p10", "P10 full trajectories of HERM, HERMES and every P9 variant on the ladders", ST.p10),
    ("p10-envelope", "P10 equal_error (Pareto lower envelope, ruling 1)", ST.p10_envelope),
    ("p11", "P11 ARK3 / ARK4 warm and cold (wp_cmp)", ST.p11),
    ("p12", "P12 NN1 (NN1_UNAVAILABLE.md unless configured)", ST.p12),
    ("p14-cfb", "P14 c_fb measurement (one short GPU task)", ST.p14_cfb),
    # bookkeeping
    ("collect", "production run folders -> table parts (priced)", ST.collect),
    ("assemble", "parts -> the campaign tables", ST.assemble),
    ("validate", "the checker -> validate.txt", ST.validate),
    ("wiring-check", "static import and attribute checks of the production modules (CPU)", None),
    ("render-slurm", "write the SLURM job script of a stage from the template (nothing submitted)", None),
    ("placeholders", "list the config keys still to fill", None),
]
ALIASES = {"p1": {"P1"}, "p2": {"P2"}, "p3": {"P3"}, "p4": {"P4"}, "p5": {"P5"}, "p6": {"P6"}, "p7": {"P7"},
           "p16-save": {"P16"}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=[c[0] for c in COMMANDS])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="override: dotted.key=value (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage", default=None, help="render-slurm: the stage the script runs")
    ap.add_argument("--out", default=None, help="render-slurm: the script path to write")
    a = ap.parse_args(argv)
    try:
        cfg = C.load(a.config, a.set)
        if a.command == "placeholders":
            for k in cfg.placeholders():
                print(k)
            return 0
        if a.command == "wiring-check":
            from . import wiring
            res = wiring.wiring_check(cfg)
            bad = 0
            for r, (ok, pr) in sorted(res.items()):
                print("%-5s %-14s %s" % ("OK" if ok else "FAIL", r, "; ".join(pr)))
                bad += int(not ok)
            return 1 if bad else 0
        if a.command == "render-slurm":
            from . import slurm
            if not (a.stage and a.out):
                raise C.Refused("render-slurm needs --stage and --out")
            p = slurm.render(cfg, a.stage, a.config, a.set, a.out)
            print("written (not submitted): %s" % p)
            return 0
        ctx = ST.Ctx(cfg, dry=a.dry_run)
        if a.command == "same-state":
            prot = set()
            for p in cfg.get_list("protocols.same_state.include"):
                prot |= ST.DEPS[p]
            return ST.same_state(ctx, prot, "same_state")
        if a.command in ALIASES:
            prot = set()
            for p in ALIASES[a.command]:
                prot |= ST.DEPS[p]
            return ST.same_state(ctx, prot, a.command.replace("-", "_"))
        fn = dict((c[0], c[2]) for c in COMMANDS)[a.command]
        return int(fn(ctx) or 0)
    except C.Refused as ex:
        print("REFUSED: %s" % ex, file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
