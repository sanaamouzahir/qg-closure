"""nr_sq_orcd_precheck.py -- ORCD-side precondition payload for
nr_sq_lockstep.sbatch (L017: a tracked file, never a job-script heredoc).

Asserts, loudly (L026 -- a missing stamp is a FAILURE, never a default):
  1. LOCKSTEP_STAGE_OK.json present and its step estimate fits the 6 h cap
     budget (nr_perfect_run.py has NO resume -- an over-budget job dies at
     the wall with only complete=false flush partials to show for it);
  2. the relayed product's sha256 equals the mseas-side stage stamp;
  3. the IC and fine_chi_obs bytes equal the mseas-side extraction record
     (LOCKSTEP_ASSET_SHA256.txt);
  4. the IC filename is the staged one (cross-host swap guard);
  5. the deployed qg package carries the square_prism mask (the fine twin
     builds its geometry from config.yaml's mask.function -- without the
     append the run dies deep inside QG() instead of here).

Usage: python nr_sq_orcd_precheck.py <member_data_dir> <ic_path>
Exit 0 = go; any assert = no-go.
"""
import hashlib
import json
import sys
from pathlib import Path

STEP_HARD_CAP = 1_050_000


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    data = Path(sys.argv[1])
    ic = Path(sys.argv[2])
    rec = json.loads((data / 'LOCKSTEP_STAGE_OK.json').read_text())

    assert int(rec['n_steps_est']) <= STEP_HARD_CAP, (
        f"steps {rec['n_steps_est']} exceed the 6h-cap budget "
        f"({STEP_HARD_CAP}) -- refusing: no resume exists")

    assert sha256(data / rec['product']) == rec['sha256']['product'], \
        'relayed product sha256 != mseas stage stamp'
    assert sha256(data / 'config.yaml') == rec['sha256']['config'], \
        'relayed config.yaml sha256 != mseas stage stamp'
    assert sha256(data / 'U_of_t.npz') == rec['sha256']['U_of_t'], \
        'relayed U_of_t.npz sha256 != mseas stage stamp'

    assert ic.name == rec['ic_name'], \
        f"IC {ic.name} != staged {rec['ic_name']} (cross-host swap?)"
    want = {}
    for line in (data / 'LOCKSTEP_ASSET_SHA256.txt').read_text().splitlines():
        h, _, p = line.partition('  ')
        if p:
            want[Path(p.strip()).name] = h.strip()
    for name, path in ((ic.name, ic),
                       ('fine_chi_obs.npz', data / 'fine_chi_obs.npz')):
        assert name in want, f'{name} absent from LOCKSTEP_ASSET_SHA256.txt'
        assert sha256(path) == want[name], f'{name} sha256 != extraction record'

    from qg._input.mask.mask import mask_library
    assert 'square_prism' in mask_library, \
        'square_prism mask NOT deployed in the ORCD qg package'

    print(f"[precheck] PASS: steps={rec['n_steps_est']} "
          f"PER={rec['periods']} t_start={rec['t_start']} "
          f"Tbar={rec['Tbar_shed']:.4f}; product/config/U/IC/chi shas OK; "
          f"square_prism present")


if __name__ == '__main__':
    main()
