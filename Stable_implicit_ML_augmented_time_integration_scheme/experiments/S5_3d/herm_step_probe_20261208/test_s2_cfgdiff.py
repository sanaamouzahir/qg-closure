"""test_s2_cfgdiff.py -- job 32426575 (9 Dec): the byte-identity test's config precondition.  Only the listed provenance
key (s2_overlay/base_config, the tree path) may differ; its sha256 and every other field are record-defining.
    python -B test_s2_cfgdiff.py"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2_job as SJ  # noqa: E402

REF = dict(quotas=dict(a=1), stage_b=dict(seed=7), s2_overlay=dict(base_config="/home/x/s5_trees/aa0f4d9c/cfg.json",
                                                                  base_config_sha256="ab", record_path_version="v"))


def main():
    assert SJ.CFG_PROVENANCE_KEYS == ("s2_overlay/base_config",)
    new = copy.deepcopy(REF)
    new["s2_overlay"]["base_config"] = "/home/x/s5_trees/69f2c484/cfg.json"
    d = SJ.cfg_diff(REF, new)
    assert not d["record_defining"] and [x["key"] for x in d["excluded"]] == ["s2_overlay/base_config"], d
    for path, val in ((("s2_overlay", "base_config_sha256"), "cd"), (("stage_b", "seed"), 8), (("quotas", "a"), 2)):
        n2 = copy.deepcopy(new)
        n2[path[0]][path[1]] = val
        d = SJ.cfg_diff(REF, n2)
        assert [x["key"] for x in d["record_defining"]] == ["/".join(path)], d
    n3 = copy.deepcopy(new)
    n3["extra"] = 1
    assert [x["key"] for x in SJ.cfg_diff(REF, n3)["record_defining"]] == ["extra"]
    print("test_s2_cfgdiff OK: tree path excluded; sha256 / seed / quota / added key are record-defining")


if __name__ == "__main__":
    main()
