"""s8_decisions_20261228.py -- Sanaa's Section 8 decisions of 28 Dec (verbatim relay:
Downloads/HERM_partI_section8_spec_20261228/DECISIONS_20261228_AS_PASTED.md), as constants for Stage 3/4.  Additive; read
by nothing that already ran (the Stage 2 job 35030090 ran tree 19296729 without this file).  Pure python at import.

1. Viscosity law: constant mu (as built in pa_ctx_s8).  mu per level = the Stage 2 calibration, mu(D) = D / (dt_max
   rho(L_mu)/mu); MU_QUOTED = the values as Sanaa quoted them (rounded), for a check against report/coefficients.json.
2. Fixed conductivity of the viscous family: lambda0 = 4.72 (d = 3) and 7.08 (d = 2), not the calibrated 4.62 / 6.886.
   (4.72: L_lambda0 = the operator of the existing conduction D = 10 case; 7.08 = 1.5 x 4.72: both at stiffness ~10.2.)
   The Stage 2 d = 2 pilot ran with 6.886 and is not repeated (declared).
3. Adams-Pade: variant (i) = Pade(3, 4) at p = 5 (two complex pole pairs), the default.
4. Piece tolerance tol_p = 1e-7 in every production run; the full-step tolerance stays 3e-10.  The LOCKED 3-D HERM
   (hermlocked, preset g10p) has tol_p = piece_floor = 3e-10 (rhem3 PRESETS['g10p']); 1e-7 is set through the preset's
   own override (preset_override piece_floor), nothing else changes.  The identity test of the new HERM (switch off/on
   vs lock 6) stays at the LOCKED tolerances.  The multistep start-up ramp keeps 'tol in place of tol_p' (start_tol =
   3e-10, the lock's).
Also (earlier relay, same day): T_k = the plain floor in 3-D (s8_herm31new.PIECE_TARGET = 'floor'); 3-D pieces keep q > 1;
every stage report gives the count of runs ending at dt/32 by piece exit rejections alone (s8_piece['end_dt32_exit_only'])."""

MU_QUOTED = {3: (2.77e-3, 0.554, 2.77, 13.9), 2: (3.96e-3, 0.792, 3.96, 19.8)}     # D = 0.01, 2, 10, 50
LEVELS = (0.01, 2.0, 10.0, 50.0)
LAMBDA0_FIXED = {3: 4.72, 2: 7.08}
ADAMS_PADE_DEFAULT = "AdamsPade5_i"          # s8_methods: Pade(3, 4)
TOL_P = 1.0e-7                               # piece tolerance (production)
TOL_FULL = 3.0e-10                           # full step (unchanged: g10p newton_tol)
TOL_P_LOCKED = 3.0e-10                       # the lock's piece_floor (identity tests only)


def herm_tol_opts(locked=False):
    """the RHEM3 option that sets tol_p on a hermLOCKED scheme (pass into hermlocked.make / s8_herm31new.make_herm31):
    locked=True -> {} (the lock's 3e-10)"""
    return {} if locked else dict(preset_override=dict(piece_floor=TOL_P))


def check_mu(coefficients, rel=5e-3):
    """report/coefficients.json['coefficients'] -> [(d, D, calibrated, quoted, ok)]: Sanaa's rounded values = ours"""
    out = []
    for d, vals in MU_QUOTED.items():
        for D, q in zip(LEVELS, vals):
            c = coefficients["%d:%g" % (d, D)]["mu"]
            out.append((d, D, c, q, abs(c / q - 1.0) <= rel))
    return out
