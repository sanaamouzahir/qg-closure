"""il_gen_nocap.py -- ABLATION entry (Sanaa 13 Nov, one change): il_gen.py's arm IL2 (stage 5's trained-net solver run)
with the rhem5 gate caps removed -- il_gate_full_max and il_gate_piece_max -> NOCAP (1e300) -- so the net is called on
every gate-open pass (pass_gate 0.2 < q_phi, no upper limit) and every rejection reads q_D after the net.  Everything
else is il_gen.py's IL2 unchanged (start, dt, N, window, reference, floor reads d, stop reads D, rhem5 class, inputs
ON, projection).  No existing file is edited: this file edits il_gen's arm table in-process before nof is imported.
Why 1e300 and not inf: rhem5.RHEM5.__init__ asserts the caps are finite (rhem5.py:48-49).  rhem4's cap test
(rhem4.py:256, `qg > g1_gate_max`) is reached only with a finite qg (the branch before it requires isfinite(qg)), so a
cap of 1e300 never fires: identical to no cap.
    <jax py> -B experiments/S5_3d/nn2_inloop1/code/il_gen_nocap.py run --case KHr_64 --N 80 --arm IL2 --out OUT
    <py> -B experiments/S5_3d/nn2_inloop1/code/il_gen_nocap.py check      (no jax: prints the arm, asserts the caps)
Runtime: the live scheme's caps are printed and asserted >= NOCAP at the arm checks (rc != 0 otherwise)."""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import il_gen as G  # noqa: E402  (no jax at import)

NOCAP = 1e300
_A = G.K.DIAG_ARMS["IL2"]
_A["opts"] = dict(_A["opts"], il_gate_full_max=NOCAP, il_gate_piece_max=NOCAP)
_A["il"] = dict(_A["il"], il_gate_full_max=NOCAP, il_gate_piece_max=NOCAP)
_A["words"] = _A["words"] + " | ABLATION 13 Nov: gate caps removed (il_gate_full_max = il_gate_piece_max = 1e300)"
_orig_checks = G._arm_checks


def _checks(sch):
    out = _orig_checks(sch)
    fm, pm = float(sch.il["il_gate_full_max"]), float(sch.il["il_gate_piece_max"])
    print("[il_gen_nocap] live gate caps: il_gate_full_max %r, il_gate_piece_max %r (il_gate %s)" % (
        fm, pm, sch.il.get("il_gate")), flush=True)
    assert fm >= NOCAP and pm >= NOCAP, ("caps not removed", fm, pm)
    out["nocap"] = dict(live=[fm, pm], want=[NOCAP, NOCAP], ok=bool(fm >= NOCAP and pm >= NOCAP))
    return out


G._arm_checks = _checks


def check():
    o = G.K.diag_arm_opts("IL2")
    print("[il_gen_nocap] arm IL2 options: %s" % {k: v for k, v in o.items() if k != "il_inputs_fn"}, flush=True)
    assert o["il_gate"] == "on" and o["il_gate_full_max"] == NOCAP and o["il_gate_piece_max"] == NOCAP, o
    assert o["piece_floor_reads"] == "d" and o["il_inputs_fn"] is G._extra_inputs, o
    assert G._arm_checks is _checks
    print("[il_gen_nocap] check OK", flush=True)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        sys.exit(check())
    sys.exit(G.main())
