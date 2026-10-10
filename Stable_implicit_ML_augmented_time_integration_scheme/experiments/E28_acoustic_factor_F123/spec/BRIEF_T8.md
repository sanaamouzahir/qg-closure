# Brief: stream T8 (heated-failure fixes after T7). Read COMMON_RULES.md first.

Source: the main thread, 2026-10-09/10, relaying that Sanaa is away for the weekend and asks for autonomous fixes.
The T7 verdict is accepted: candidate (a) passes without heat. The chosen arm is F3adA-k2-F2(a).

Task: one change at a time, each entered in the LOG ledger. Cases: the heated wave at rest and the heated wave at
Mach 0.3 (heat 30, and 1000 where cheap). CFL 4 / 8 / 16 / 32. Parent arm = the T7 chosen arm F3adA-k2-F2(a), and also
F2(a) where it is informative.

1. **Sound speed in L_ac's Roe dissipation.** Make it consistent with J. J uses the adiabatic c; the dissipation of (a)
   uses the heat-consistent c_e. Try |Â| built with the adiabatic c in the dissipation term only, keeping the central
   part of L_ac heat-consistent. Check the symbol first (T7 table format), then the inner iterations.
2. **Heat-block tolerance inside the preconditioner.** Production CG at 1e-3 against 1e-5 and 1e-7 (and 1e-10 as the
   exact reference), with measured cost: raw f-calls and wall per step. Question: does a tighter heat CG lower the
   TOTAL cost per step (inner iterations × cost per M⁻¹)? Cover the inner solve and a short march.
3. **Sign-changing velocity in F2.** Use the local |u| in the boost, or switch the boost off where u changes sign
   (state which variant is which; one change each). Test on the 1% velocity-ripple probe from T7, then on the heated
   states.
4. **The CFL-8 step-1 failure on the floor rule.** Find out whether the floor band's rescue pass at τ_in/10 (ON by
   default in the E25 code: read experiments/E25_e1_guard/code/e25_guard.py and e25_gpu.py READ-ONLY) rescues it. If
   the 1D driver (t2_*.py, Step28) lacks the rescue pass, implement it in your own module as a mirror of E25, declared.
   Coordinate with the T2/T3 stream, which classifies stops (LOG "[T8 -> T2]" lines).

Deliverables: report/T8_heated_fixes.md, with the arm to carry into 3D stated clearly at the TOP. Lane A1 (E29, the 3D
build) reads it. Include tables rebuilt from finished runs, the ledger of changes with their effect, and pass/fail.
Never touch E27 processes. Cores: at most 3 (shared machine).
