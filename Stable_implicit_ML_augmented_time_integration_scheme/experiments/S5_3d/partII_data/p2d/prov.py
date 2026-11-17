"""p2d.prov -- provenance of a campaign folder (spec 2.2): resolved config, code commit, sha256 of every input,
provenance.csv (one row per reused / input file: path, sha256, converter or stage, target table) and LOG.md (orders,
settings, seeds, job ids, deviations, problems).  Stdlib only.

Campaign folder: <campaign.results_root>/partII_<campaign.tag>_<campaign.date>/  (date 'auto' = today, UTC)."""
import csv
import datetime as _dt
import hashlib
import json
import os
import subprocess
import time

PROV_COLS = ("path", "sha256", "bytes", "role", "converter_or_stage", "target_table", "utc")


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def campaign_dir(cfg):
    root = cfg.get("campaign.results_root")
    tag = cfg.get("campaign.tag")
    date = str(cfg.get("campaign.date"))
    if date == "auto":
        date = _dt.datetime.utcnow().strftime("%Y%m%d")
    if not (len(date) == 8 and date.isdigit()):
        from .config import Refused
        raise Refused("campaign.date %r: yyyymmdd or 'auto'" % date)
    return os.path.join(root, "partII_%s_%s" % (tag, date))


def code_commit(tree_root):
    """the commit of the code tree: git rev-parse HEAD, else the first 40-hex token of DEPLOY_COMMIT.txt / COMMIT.txt
    (the deployed trees carry one); None if neither exists (recorded as such, never invented)"""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tree_root, capture_output=True, text=True, timeout=30)
        tok = out.stdout.strip()
        if out.returncode == 0 and len(tok) == 40:
            return tok
    except (OSError, subprocess.SubprocessError):
        pass
    import re
    for name in ("DEPLOY_COMMIT.txt", "COMMIT.txt"):
        for base in (tree_root, os.path.dirname(tree_root)):
            p = os.path.join(base, name)
            if os.path.isfile(p):
                for tok in open(p, encoding="utf-8").read().split():
                    if re.fullmatch(r"[0-9a-f]{40}", tok):
                        return tok
    return None


def input_files(resolved, keys_suffix=("_path", "_file", "_json", "_csv")):
    """every config string that names an existing FILE (any key; plus keys ending in keys_suffix even if absent ->
    returned as missing so the caller can refuse)"""
    found, missing = [], []

    def walk(d, path):
        if isinstance(d, dict):
            for k, v in d.items():
                walk(v, "%s%s." % (path, k))
                if isinstance(v, str) and k.endswith(keys_suffix) and not os.path.isfile(v):
                    missing.append((path + k, v))
        elif isinstance(d, list):
            for i, v in enumerate(d):
                walk(v, "%s%d." % (path, i))
        elif isinstance(d, str) and (os.sep in d or "/" in d) and os.path.isfile(d):
            found.append((path[:-1], d))
    walk(resolved, "")
    return found, missing


class Prov:
    """append-only provenance / LOG writer of one campaign folder"""

    def __init__(self, out_dir, dry=False):
        self.out = out_dir
        self.dry = dry
        if not dry:
            os.makedirs(out_dir, exist_ok=True)

    def log(self, text, section=None):
        line = "- %s %s%s\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                ("[%s] " % section) if section else "", text)
        if self.dry:
            print("[dry LOG] " + line.rstrip())
            return
        p = os.path.join(self.out, "LOG.md")
        new = not os.path.exists(p)
        with open(p, "a", encoding="utf-8") as fh:
            if new:
                fh.write("# LOG (Part II data campaign)\n\nOrders, settings, seeds, job ids, deviations, problems. "
                         "Append-only.\n\n")
            fh.write(line)

    def file_row(self, path, role, stage, table=""):
        row = dict(path=os.path.abspath(path), sha256=sha256_file(path) if os.path.isfile(path) else "",
                   bytes=(os.path.getsize(path) if os.path.isfile(path) else ""), role=role,
                   converter_or_stage=stage, target_table=table,
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if self.dry:
            return row
        p = os.path.join(self.out, "provenance.csv")
        new = not os.path.exists(p)
        with open(p, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=PROV_COLS)
            if new:
                w.writeheader()
            w.writerow(row)
        return row

    def stage_start(self, cfg, stage, extra_inputs=()):
        """at the start of every stage: the resolved config (+ sha), the code commit, the sha256 of every input file;
        all in provenance.csv and LOG.md"""
        res = cfg.resolved()
        blob = json.dumps(res, indent=1, sort_keys=True, default=str)
        sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        tree = cfg.get("code.tree_root")
        commit = code_commit(tree) if os.path.isdir(tree) else None
        want = str(cfg.get("code.commit"))
        if want != "auto" and commit is not None and commit != want:
            from .config import Refused
            raise Refused("code.commit %s != the tree's commit %s (%s)" % (want, commit, tree))
        if not self.dry:
            os.makedirs(os.path.join(self.out, "config"), exist_ok=True)
            p = os.path.join(self.out, "config", "resolved_%s_%s.json" % (stage, sha[:12]))
            if not os.path.exists(p):
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(blob)
            self.file_row(p, "resolved config", stage)
            if cfg.source:
                self.file_row(cfg.source, "config file", stage)
        found, _missing = input_files(res)
        for key, path in list(found) + [(k, p) for k, p in extra_inputs]:
            self.file_row(path, "input (%s)" % key, stage)
        self.log("stage %s start: config sha256 %s, overrides %s, code commit %s (config %s), %d input files hashed" % (
            stage, sha, cfg.overrides or "none", commit, want, len(found) + len(extra_inputs)), "provenance")
        return dict(config_sha256=sha, commit=commit)
