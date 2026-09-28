"""Read-only viewer (pure python, login-node safe):  python show_entries.py [--results results] <substring> [...]
Prints status, count, mean_ms and count_detail (compact) of every recorded entry whose id contains ALL substrings.
--extra KEY prints extra[KEY] too."""
import argparse
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("subs", nargs="*")
ap.add_argument("--results", default=None)
ap.add_argument("--extra", default=None)
ap.add_argument("--maxlen", type=int, default=900)
a = ap.parse_args()
if a.results:
    os.environ["E4_RESULTS_DIR"] = a.results
from e4_paths import RESULTS_DIR  # noqa: E402

for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "L*", "entries", "*.json"))):
    try:
        r = json.load(open(p))
    except Exception as ex:
        print("unreadable", p, ex)
        continue
    row = r["row"]
    eid = row["entry_id"]
    if not all(s in eid for s in a.subs):
        continue
    cd = json.dumps(row.get("count_detail"), separators=(",", ":"), default=str)
    print("%s | %s | count=%s | mean_ms=%s | peak=%s" % (eid, row["status"], row.get("count"), row.get("mean_ms"),
                                                        row.get("peak_mem_GB")))
    print("    cd:", cd[:a.maxlen])
    if a.extra:
        print("    extra[%s]:" % a.extra, json.dumps(r["extra"].get(a.extra), default=str)[:a.maxlen])
