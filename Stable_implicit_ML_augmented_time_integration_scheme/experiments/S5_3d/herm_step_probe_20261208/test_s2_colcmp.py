"""test_s2_colcmp.py -- job 32431885 (9 Dec): the byte-identity test's column rule.  Only COL_EXCLUDED may differ; a
trainer-read column (q_phi, sha256, ustar_method ...) or a column present on one side only is a difference; fd_off of
the ref rows is derived by v2_stageb.fd_check's rule.        python -B test_s2_colcmp.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2_job as SJ  # noqa: E402


def main():
    assert set(SJ.COL_EXCLUDED) == {"rec_sha256_file", "step_sha256_file", "gen_node", "gen_cpu_model", "c8_off"}
    base = dict(rid="r1", q_phi="0.5", sha256="aa", ustar_method="plain", fd_off="0", fd_map_residual="1e-13",
                c8_off="0", gen_node="n1", rec_sha256_file="x")
    other = dict(base, c8_off="1", gen_node="n2", rec_sha256_file="y")
    assert SJ.compare_columns({"r1": base}, {"r1": other}) == []
    for col, v in (("q_phi", "0.6"), ("sha256", "bb"), ("ustar_method", "newton"), ("fd_off", "")):
        got = SJ.compare_columns({"r1": base}, {"r1": dict(other, **{col: v})})
        assert len(got) == 1 and (" %s:" % col) in got[0], got
    o2 = dict(other)
    o2.pop("ustar_method")
    assert len(SJ.compare_columns({"r1": base}, {"r1": o2})) == 1
    try:
        rows = SJ.index_like([dict(rid="r1", fd_map_residual="2e-11"), dict(rid="r2", fd_map_residual="1e-13"),
                              dict(rid="r3", fd_map_residual="")])
        assert [r.get("fd_off") for r in rows] == ["1", "0", None], rows
    except ImportError as ex:                       # v2_stageb's import chain needs the ORCD tree (jax etc.)
        print("index_like SKIPPED here: %s" % ex)
    print("test_s2_colcmp OK: only the 5 listed columns may differ; trainer-read columns and fd_off are compared")


if __name__ == "__main__":
    main()
