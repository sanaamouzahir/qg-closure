# copied unchanged from helper B (scratchpadinloop1B) except the exit code line at the end
import pickle
import sys

import numpy as np

a, b = (pickle.load(open(p, "rb")) for p in sys.argv[1:3])
res = {}
res["states"] = len(a["states"]) == len(b["states"]) and all(
    x[0] == y[0] and np.array_equal(x[1], y[1]) for x, y in zip(a["states"], b["states"]))
for k in ("rc", "cnt", "led", "v3cnt", "subnet", "e_log", "rows", "n_net", "n_pieces", "n_steps"):
    try:
        res[k] = bool(a[k] == b[k])
    except Exception:  # noqa: BLE001
        res[k] = repr(a[k]) == repr(b[k])
il = b.get("il") or {}
print("off vs on:", res)
print("steps %d, accepted states %d, net calls %d, pieces %d" % (b["n_steps"], len(b["states"]), b["n_net"], b["n_pieces"]))
print("il_rec:", {k: v for k, v in il.items() if k != "shadow_led"})
print("shadow ledger keys charged:", sorted((il.get("shadow_led") or {}).keys())[:12])
ok = all(res.values()) and il.get("n_est", 0) > 0 and not il.get("problems") and not il.get("shadow_is_live") \
    and not il.get("shadow_p_is_live_p") and bool(il.get("shadow_led"))
print("TOY16 BIT-IDENTITY:", "PASS" if ok else "FAIL")

sys.exit(0 if ok else 1)          # lead: a FAIL kills the job (critical task)
