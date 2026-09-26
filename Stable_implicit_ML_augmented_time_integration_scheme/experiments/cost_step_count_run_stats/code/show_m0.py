"""Login-safe: per-config table of the M0 pre-flight entries.  python show_m0.py [results_dir]"""
import glob, json, os, sys
from e2_paths import E2
for p in sorted(glob.glob(os.path.join(E2, sys.argv[1] if len(sys.argv) > 1 else "results", "entries", "M0__*.json"))):
    r = json.load(open(p))
    cd = r["row"]["count_detail"]
    print(r["row"]["entry_id"], "pass", cd["pass"], "jvp_rule", r["row"].get("jvp_rule"))
    for k, v in cd["per_config"].items():
        d = v["agree_by_dilation"]
        print("  %-6s pass=%s bitwise=%s lin=%.2e agree8=%.2e | dil0 %.2e dil2 %.2e dil4 %.2e dil12 %.2e | stock_add_out %.2e | lin(linearize) %.2e | lin_vs_jvp %.2e (out %.2e)"
              % (k, v["pass"], v["primal_bitwise"], v["lin_max"], v["agree_max"], d["0"], d["2"], d["4"], d["12"],
                 v["stock_add_outside"], v["lin_linearize"], v["linearize_vs_jvp_rand"], v["linearize_vs_jvp_rand_outside"]))
