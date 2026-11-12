#!/usr/bin/env python3
"""GPU / host-memory sampler for the combined NN2 diagnostic job (no JAX, stdlib only).

Every --interval seconds:
  * whole GPU: utilization.gpu, memory.used, memory.total (nvidia-smi --query-gpu);
  * per process: used GPU memory (nvidia-smi --query-compute-apps) and SM/memory utilisation
    (nvidia-smi pmon -c 1, best effort);
  * per task: the sum over the task's process tree of GPU memory and host RSS.
A GPU process is mapped to a task by walking its /proc parent chain up to a task root pid listed in --pidmap
(lines "<task> <pid>", appended by the launcher as tasks start).
Writes one CSV row per (sample, task) plus a "gpu" row, and rewrites --peak (JSON) with the running peaks.
"""
import argparse
import csv
import json
import os
import subprocess
import time


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""


def read_pidmap(path):
    roots = {}
    try:
        with open(path) as f:
            for line in f:
                p = line.split()
                if len(p) == 2:
                    roots[int(p[1])] = p[0]
    except OSError:
        pass
    return roots


def ppid(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            s = f.read()
        return int(s[s.rindex(")") + 2:].split()[1])
    except Exception:
        return None


def task_of(pid, roots):
    seen = 0
    while pid and pid > 1 and seen < 64:
        if pid in roots:
            return roots[pid]
        pid = ppid(pid)
        seen += 1
    return None


def rss_mib(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def all_pids():
    try:
        return [int(d) for d in os.listdir("/proc") if d.isdigit()]
    except OSError:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pidmap", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--peak", required=True)
    ap.add_argument("--interval", type=float, default=60.0)
    a = ap.parse_args()
    peak = {"gpu_used_mib": 0.0, "gpu_util_max": 0.0, "tasks": {}}
    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "who", "gpu_util_pct", "gpu_mem_used_mib", "gpu_mem_total_mib",
                        "task_gpu_mem_mib", "task_sm_pct", "task_mem_pct", "task_rss_mib", "n_procs", "pids"])
        while True:
            t = time.strftime("%Y-%m-%dT%H:%M:%S")
            g = sh(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits"]).strip().splitlines()
            gu, gm, gt = ([x.strip() for x in g[0].split(",")] + ["", "", ""])[:3] if g else ("", "", "")
            roots = read_pidmap(a.pidmap)
            per = {k: {"gpu": 0.0, "sm": 0.0, "mem": 0.0, "rss": 0.0, "pids": []} for k in set(roots.values())}
            for line in sh(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits"]).strip().splitlines():
                try:
                    pid, mem = [x.strip() for x in line.split(",")[:2]]
                    k = task_of(int(pid), roots)
                    if k:
                        per[k]["gpu"] += float(mem)
                        per[k]["pids"].append(int(pid))
                except Exception:
                    continue
            for line in sh(["nvidia-smi", "pmon", "-c", "1", "-s", "u"]).splitlines():
                p = line.split()
                if len(p) >= 5 and not line.startswith("#") and p[1].isdigit():
                    k = task_of(int(p[1]), roots)
                    if k:
                        for j, key in ((3, "sm"), (4, "mem")):
                            try:
                                per[k][key] += float(p[j])
                            except ValueError:
                                pass
            for pid in all_pids():
                k = task_of(pid, roots)
                if k:
                    per[k]["rss"] += rss_mib(pid)
            w.writerow([t, "gpu", gu, gm, gt, "", "", "", "", "", ""])
            for k in sorted(per):
                v = per[k]
                w.writerow([t, k, gu, gm, gt, f"{v['gpu']:.0f}", f"{v['sm']:.0f}", f"{v['mem']:.0f}",
                            f"{v['rss']:.0f}", len(v["pids"]), " ".join(map(str, v["pids"]))])
                pk = peak["tasks"].setdefault(k, {"gpu_mem_peak_mib": 0.0, "rss_peak_mib": 0.0, "sm_pct_max": 0.0})
                pk["gpu_mem_peak_mib"] = max(pk["gpu_mem_peak_mib"], v["gpu"])
                pk["rss_peak_mib"] = max(pk["rss_peak_mib"], round(v["rss"]))
                pk["sm_pct_max"] = max(pk["sm_pct_max"], v["sm"])
            fh.flush()
            try:
                peak["gpu_used_mib"] = max(peak["gpu_used_mib"], float(gm))
                peak["gpu_util_max"] = max(peak["gpu_util_max"], float(gu))
            except ValueError:
                pass
            peak["last_sample"] = t
            tmp = a.peak + ".tmp"
            with open(tmp, "w") as f:
                json.dump(peak, f, sort_keys=True)
            os.replace(tmp, a.peak)
            time.sleep(a.interval)


if __name__ == "__main__":
    main()
