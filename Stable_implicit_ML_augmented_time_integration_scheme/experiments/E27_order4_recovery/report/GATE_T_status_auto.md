# E26 status (2026-10-10T17:08:59+00:00)

- group S: 0/6 recorded; GROUP_DONE False
- group T: 10/58 recorded; GROUP_DONE False
  - NEW|TGVL_128|x2|gt: ok
  - NEW|TGVL_128|x5|gt: ok
  - NEW|TGVL_128|x10|gt: ok
  - NEW|TGVL_128|x20|gt: ok
  - NEW|TGVL_128|x40|gt: ok
  - NEW|TGVL_128|x80|gt: ok
  - NEW|TGVL_128|x120|gt: ok
  - NEW|TGVL_128|x150|gt: ok
  - LOCK|TGVL_128|x10: ok
  - LOCK|TGVL_128|x40: ok
- group W: 0/19 recorded; GROUP_DONE False
- group H: 4/17 recorded; GROUP_DONE False
  - NEW|H1_128|x10|g: ok
  - NEW|H1_128|x20|g: ok
  - NEW|H1_128|x50|g: ok
  - NEW|H1_128|x90|g: ok
- group B: 5/18 recorded; GROUP_DONE False
  - NEW|HOT_64|x50|ii5g: ok
  - NEW|HOT_64|x100|ii5g: ok
  - NEW|HOT_64|x200|ii5g: ok
  - NEW|HOT_64|x500|ii5g: ok
  - NEW|HOT_64|x1000|ii5g: failed_step

## STOP-and-reconcile items
- TGVL_128: scheme error at K decreases from M = 2 (1.57e-10) to M = 5 (3.11e-11): non-monotone, reconcile
- TGVL_128: scheme 2 h without guard refusals differs from E17 arm a by 0.00752 relative
- TGVL_128: scheme 5 h without guard refusals differs from E17 arm a by 0.915 relative
- TGVL_128: scheme 10 h without guard refusals differs from E17 arm a by 0.948 relative
- TGVL_128: scheme 20 h without guard refusals differs from E17 arm a by 0.89 relative
- TGVL_128: scheme 40 h without guard refusals differs from E17 arm a by 0.366 relative
