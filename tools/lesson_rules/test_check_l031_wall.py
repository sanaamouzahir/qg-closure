"""Tests for tools/lesson_rules/check_l031_wall.py (rule L031: a requeued run's cost read from end.json outside a
per-segment loop; 2026-12-16 HERM wall audit).

    python -m pytest tools/lesson_rules/test_check_l031_wall.py -q

Positives are the real shapes: ht_jobs_report.py (02060449) `steps=end.get("n_steps")` on the last segment's end.json
and `k=e.get("k", e.get("n_steps"))` on the run end.json; herm_full_tables.py's flattened `end.wall_s` column.
Negatives: hm_c0_run.hermes_totals' per-segment loop (verbatim), pa_wall.py (exempt), waivers.
The REAL files are also scanned from git (the commits named below): the incident file must be flagged at the
incident lines, the writers and the fix must be clean."""
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_l031_wall as cl  # noqa: E402

S5 = "Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/"


def l031(src, name="x.py"):
    return cl.scan_l031(textwrap.dedent(src), name)


POSITIVE = {
    # ht_jobs_report.py 02060449 lines 123-136 (shape): last segment's end.json, tuple-unpacked with `or {}`
    "ht_last_segment_end": '''
        seg = last_seg(d)
        end, meta, ha = rj(os.path.join(seg, "end.json")) or {}, rj(os.path.join(d, "meta.json")) or {}, \\
            rj(os.path.join(seg, "ht_arm.json")) or {}
        r = dict(steps=end.get("n_steps"), status=end.get("status"))
    ''',
    "run_end_json_direct": '''
        import json
        w = json.load(open(os.path.join(task, "end.json")))["wall_s"]
    ''',
    "run_end_json_via_path_name": '''
        p = os.path.join(task, "end.json")
        e = json.load(open(p))
        per_step = e["wall_s"] / e["n_steps"]
    ''',
    "reference_leg_last_process": '''
        e = rjson(os.path.join(d, "end.json"))
        wall = e.get("wall_segment_s")
    ''',
    "flattened_column": '''
        for row in rows:
            cost = float(row["end.wall_s"])
    ''',
    "inside_function": '''
        def cost(d):
            e = rjson(os.path.join(d, "end.json")) or {}
            return e.get("wall_s")
    ''',
}

NEGATIVE = {
    # hm_c0_run.hermes_totals 30f3b632 lines 527-529, verbatim: a per-segment loop (the rule's accepted form)
    "hermes_totals_seg_loop": '''
        for e in sorted(glob.glob(os.path.join(d, "seg_*", "end.json"))):
            j = rjson(e)
            wall += float(j.get("wall_s") or 0)
    ''',
    "seg_dir_loop": '''
        for sd in sorted(glob.glob(os.path.join(d, "seg_*"))):
            en = rjson(os.path.join(sd, "end.json"))
            tot += en["wall_s"]
    ''',
    "seg_comprehension": '''
        tot = sum(rjson(os.path.join(s, "end.json"))["wall_s"] for s in segs)
    ''',
    "other_keys_only": '''
        e = rjson(os.path.join(d, "end.json")) or {}
        ok = e.get("status") == "ok" and e.get("t_reached") is not None
    ''',
    "steps_rows_not_end": '''
        for r in rows_of(os.path.join(seg, "steps.jsonl")):
            w += r.get("wall_s") or 0.0
    ''',
    "derived_value_not_end": '''
        e = rjson(os.path.join(d, "end.json"))
        r = run_wall(d)
        x = r["wall_s"]
    ''',
    "waiver_lesson_ok": '''
        e = rjson(os.path.join(d, "end.json"))
        last = e["wall_s"]  # lesson-ok: L031 single-segment smoke, labelled last segment
    ''',
    "run_wall_function": '''
        def run_wall(task_dir):
            e = rjson(os.path.join(task_dir, "end.json"))
            return e.get("wall_s")
    ''',
}


@pytest.mark.parametrize("name", sorted(POSITIVE))
def test_positive(name):
    assert l031(POSITIVE[name]), name


@pytest.mark.parametrize("name", sorted(NEGATIVE))
def test_negative(name):
    assert l031(NEGATIVE[name]) == [], (name, l031(NEGATIVE[name]))


def test_bare_waiver_still_reported():
    assert l031('''
        e = rjson(os.path.join(d, "end.json"))
        last = e["wall_s"]  # convention-ok:
    ''')


def test_pa_wall_file_exempt():
    assert l031(POSITIVE["run_end_json_direct"], "experiments/pa_wall.py") == []


def _git_show(rev, path):
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                          cwd=str(Path(__file__).resolve().parent)).stdout.strip()
    r = subprocess.run(["git", "show", "%s:%s" % (rev, path)], capture_output=True, text=True, cwd=root,
                       encoding="utf-8", errors="replace")
    assert r.returncode == 0, "git show %s:%s failed (fetch the branches): %s" % (rev, path, r.stderr[:200])
    return r.stdout


def test_real_incident_file_flagged():
    src = _git_show("02060449", S5 + "hermes_test_eqs_20261207/ht_jobs_report.py")
    hits = cl.scan_l031(src, "ht_jobs_report.py")
    lines = sorted(i for i, _ in hits)
    assert lines == [110, 136], hits
    assert 'steps=end.get("n_steps")' in src.splitlines()[135]


@pytest.mark.parametrize("rev,path", [
    ("30f3b632", S5 + "hermes_c0_20261210/hm_c0_run.py"),
    ("97be31a1", S5 + "paper_anchored_herm_20261206/pa_run.py"),
    ("b2a74b4e", S5 + "paper_anchored_herm_20261206/pa_wall.py"),
    ("b2a74b4e", S5 + "paper_anchored_herm_20261206/herm_full_tables_v2.py"),
    ("b2a74b4e", S5 + "paper_anchored_herm_20261206/herm_full_tables.py"),
])
def test_real_clean_files(rev, path):
    assert cl.scan_l031(_git_show(rev, path), path) == []
