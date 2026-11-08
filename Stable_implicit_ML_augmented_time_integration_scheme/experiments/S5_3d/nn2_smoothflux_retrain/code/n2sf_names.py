"""n2sf_names.py -- the ONE place that names the stop rule of the NN2 smooth-flux retrain (stdlib only; spec
experiments/S5_3d/spec/G10_STOP_FIX_spec.md v2.1: "g10s", rhem3.PRESETS['g10s'], hfa ARMS g10s_plain / g10s_net).
Every data-generation and evaluation arm of this job uses these names.  The run_ltj2 rows (g10_plain, netA, netB) ran
under the old stop rule and stay as comparison rows only."""
PRESET = "g10s"
ARM_PLAIN = PRESET + "_plain"
ARM_NET = PRESET + "_net"
RULE_LABEL = "g7 + preset %s (rhem3.PRESETS['%s'])" % (PRESET, PRESET)
KMAX = 10                  # Sanaa 8 Nov: "let's have it take 10 instead of 6, fallbacks included" (old nets: 6)
OLD_RULE_WORDS = "old stop rule"
NEW_RULE_WORDS = "new stop rule"
