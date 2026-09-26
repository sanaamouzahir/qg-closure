"""Login-safe: route comparison (forced jvp route vs production linearize route) on H1_64, B1_64 for M4b/M4c/M6."""
import glob, json, os
from e2_paths import E2
D = os.path.join(E2, "results", "entries")
def load(eid):
    p = os.path.join(D, eid.replace("|", "__").replace(",", "_") + ".json")
    return json.load(open(p)) if os.path.exists(p) else None
for s in ("H1", "B1"):
    for tag, ts in (("JE", "E"), ("JC", "C")):
        for k in (40, 60):
            a = load("M4|%s|64|%s|on|arnoldi_%s_%d_stable_tangent|-" % (s, ts, tag, k))
            b = load("M4|%s|64|%s|on|arnoldi_%s_%d_jvproute_stable_tangent|-" % (s, ts, tag, k))
            if not a or not b:
                print(s, tag, k, "missing"); continue
            ra = a["row"]["count_detail"]; rb = b["row"]["count_detail"]
            ta = ra.get("top10") or ra.get("ritz_top10") or ra; tb = rb.get("top10") or rb.get("ritz_top10") or rb
            print(s, tag, k, "modes", a["extra"].get("operator", {}).get("operator_mode"), b["extra"].get("operator", {}).get("operator_mode"))
            print("   lin :", json.dumps(ta)[:300]); print("   jvp :", json.dumps(tb)[:300])
    for v in ("am4_hf", "am4_rand", "bdf4_hf", "bdf4_rand"):
        for m in (1, 5, 20):
            a = load("M6|%s|64|C|on|%s_stable_tangent|%d" % (s, v, m)); b = load("M6|%s|64|C|on|%s_jvproute_stable_tangent|%d" % (s, v, m))
            if not a or not b:
                print(s, v, m, "missing"); continue
            ca, cb = a["row"]["count_detail"], b["row"]["count_detail"]
            print("%s %-9s h%-2d lin its %s/%s/%s/%s res %.2e | jvp its %s/%s/%s/%s res %.2e | %s %s" % (
                s, v, m, ca["its_1e-6"], ca["its_1e-8"], ca["its_1e-10"], ca["its_1e-12"], ca["true_final_residual"],
                cb["its_1e-6"], cb["its_1e-8"], cb["its_1e-10"], cb["its_1e-12"], cb["true_final_residual"],
                a["row"]["status"], b["row"]["status"]))
