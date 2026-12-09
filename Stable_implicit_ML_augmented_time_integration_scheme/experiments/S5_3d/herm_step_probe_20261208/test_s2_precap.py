"""test_s2_precap.py -- the pre-generation cap (scratch incident 9 Dec), pure (no GPU, no ORCD data):
(1) on random selections with random generation drops, whenever precap_check passes, thin() over the generated subset
keeps EXACTLY the rids thin() keeps over every selected pass (the unfixed run); (2) precap_check flags a forced exhaustion;
(3) under the cap precap is the identity.   python -B test_s2_precap.py"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2_records as SR  # noqa: E402

META = dict(case="TGV_x_64")
LAB = "TGVk_64"


def passes(rng, n_rungs, per):
    out = []
    for N in range(100, 100 + 10 * n_rungs, 10):
        for n in range(per):
            for k in rng.sample(range(2, 12), rng.randint(1, 3)):
                out.append(dict(case=LAB, rung=N, n=n, k=k, q_phi="%.6f" % rng.uniform(0.41, 2.5), pick="first"))
    return out


def final_rows(ps, dropped):
    """what finish() sees: augmented rows (keep 0 + drop_reason for the label filter / F5 drops), no pick column"""
    rows = []
    for r in SR.precap_rows(ps, META, LAB):
        r = dict(r)
        if r["rid"] in dropped:
            r.update(keep=0, drop_reason="label_filter_1pct")
        else:
            r.update(keep=1, drop_reason="")
        rows.append(r)
    return rows


def kept(rows):
    return {r["rid"] for r in rows if str(r["keep"]) == "1"}


def main():
    rng = random.Random(7)
    n_ok = n_flag = 0
    for trial in range(300):
        ps = passes(rng, rng.randint(2, 9), rng.randint(5, 60))
        cap = rng.randint(20, max(21, len(ps) - 1))
        drop_p = rng.choice((0.0, 0.01, 0.05, 0.2))
        dropped = {r["rid"] for r in SR.precap_rows(ps, META, LAB) if rng.random() < drop_p}
        unf = final_rows(ps, dropped)
        SR.thin(unf, cap)
        sub, rep = SR.precap(ps, META, LAB, cap)
        fx = final_rows(sub, dropped)
        SR.thin(fx, cap)
        ok, det = SR.precap_check(fx, rep)
        if ok:
            assert kept(fx) == kept(unf), (trial, len(kept(fx)), len(kept(unf)))
            n_ok += 1
        else:
            n_flag += 1
        assert len(sub) <= len(ps)
    # (2) forced exhaustion: drop every generated pass of one truncated cell beyond its allocation
    ps = passes(random.Random(1), 3, 60)
    sub, rep = SR.precap(ps, META, LAB, 40)
    assert rep["truncated"]
    cell = sorted(rep["truncated_cells"])[0]
    rids = rep["truncated_cells"][cell]["rids"]
    dropped = set(rids[: len(rids) - 1])
    fx = final_rows(sub, dropped)
    SR.thin(fx, 40)
    ok, det = SR.precap_check(fx, rep)
    assert not ok and any("exhausted" in b for b in det["bad"]), det
    # (3) under the cap: identity
    ps = passes(random.Random(2), 2, 5)
    sub, rep = SR.precap(ps, META, LAB, len(ps) + 5)
    assert sub == ps and not rep["truncated"]
    print("test_s2_precap OK: %d trials exact, %d flagged by precap_check (never silently different)" % (n_ok, n_flag))


if __name__ == "__main__":
    main()
