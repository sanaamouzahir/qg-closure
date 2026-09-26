"""Pure python (no jax; login-safe): print the rows of a results store's entries matching a substring.
    python dev_linalg_show.py results_dev_linalg [substring] [--extra key1,key2]
"""
import glob
import json
import os
import sys

from e2_paths import E2

store = sys.argv[1]
sub = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else ""
keys = []
if "--extra" in sys.argv:
    keys = sys.argv[sys.argv.index("--extra") + 1].split(",")
for p in sorted(glob.glob(os.path.join(E2, store, "entries", "*.json"))):
    r = json.load(open(p))
    row = r["row"]
    if sub not in row["entry_id"]:
        continue
    print("%s | st=%s count=%s mean_ms=%s compile_s=%s peak=%s z_L=%s" % (
        row["entry_id"], row["status"], row["count"], row["mean_ms"], row["compile_s"], row["peak_mem_GB"],
        row["z_L"]))
    print("   cd:", json.dumps(row["count_detail"])[:1500])
    for k in keys:
        cur = r["extra"]
        for part in k.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        print("   %s: %s" % (k, json.dumps(cur, default=str)[:1500]))
