# J9 tier 1 (stop rule eest): R1 at 20x and R2, per step (numbers only)

Extracted 2026-10-05 from results/entries on ORCD.  Configs: c = E6 baseline + SBDF2 predictor (old W_4); d = c with L = L_kappa; a = new step (SBDF2 + constant W_4), L exact; b = a with L = L_kappa.  'prec-heat' = heat-only preconditioner twin (J9-5), otherwise heat x flow.  Cases: TGVr = Taylor-Green, Q1a = heater (t ~ 0.6), B2 = shocked blast (t = 0.5).
Columns: m = outer iterations; in = FGMRES iterations per outer; cg = mean CG iterations per heat factor; pcg = predictor CG iterations; tf = step cost in t_f; err = step error vs RK3 (spec-2.9 norm); eest = e_est; ref = RK3 reference's own error (h vs h/2); uP/un = |u^P|/|u_n|; minp = min pressure of u_{n+1}; nf = first non-finite (step@phase field cell; blank when the non-finite value arose in f(u^{k+1}), which these rows did not yet record -- added to the code 2026-10-05).  cost/(3 m) vs RK3 = tf/60 at 20x, tf/90 at 30x.

```
## J9c|R1|TGVr_64|x20|w4-poly|n10 | Taylor-Green 64 x20 status nonfinite steps 2 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.3 pcg=21 tf=4200 err=1.69e-04 eest=1.9e-02 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=2 in=100/100 cg=5.7 pcg=21 tf=847 err=1.26e-01 eest=1.7e+00 ref=3.4e-10 uP/un=1.0000 minp=-9.19e-02 nf=
## J9c|R1|TGVr_64|x20|prec-heat_w4-poly|n10 | Taylor-Green 64 x20 status nonfinite steps 2 flag None
  s1 m=5 in=25/13/15/15/17 cg=6.7 pcg=21 tf=317 err=9.72e-04 eest=1.9e-02 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=1 in=29 cg=7.3 pcg=23 tf=113 err=3.55e-01 eest=1.6e+01 ref=3.4e-10 uP/un=1.0000 minp=-1.38e+01 nf=
## J9d|R1|TGVr_64|x20|L-frozen_w4-poly|n10 | Taylor-Green 64 x20 status nonfinite steps 2 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.5 pcg=21 tf=4094 err=2.05e-03 eest=4.3e-02 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=1 in=100 cg=6.5 pcg=22 tf=423 err=1.31e+00 eest=4.7e+01 ref=3.4e-10 uP/un=1.0000 minp=-9.71e+01 nf=
## J9d|R1|TGVr_64|x20|L-frozen_prec-heat_w4-poly|n10 | Taylor-Green 64 x20 status nonfinite steps 2 flag None
  s1 m=5 in=17/9/10/10/10 cg=6.7 pcg=21 tf=193 err=1.02e-03 eest=4.3e-02 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=1 in=30 cg=7.4 pcg=23 tf=102 err=3.90e-01 eest=3.7e+01 ref=3.4e-10 uP/un=1.0000 minp=-3.66e+01 nf=
## J9a|R1|TGVr_64|x20|base|n10 | Taylor-Green 64 x20 status not_converged steps 10 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.5 pcg=21 tf=4342 err=1.51e-05 eest=1.6e-03 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.0 pcg=21 tf=4321 err=3.36e-05 eest=5.5e-03 ref=3.4e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s3 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.0 pcg=21 tf=4306 err=6.38e-05 eest=1.2e-02 ref=4.9e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s4 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.0 pcg=21 tf=4277 err=1.58e-04 eest=1.5e-02 ref=6.1e-10 uP/un=1.0000 minp=5.70e-01 nf=
  s5 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.2 pcg=22 tf=4247 err=7.93e-04 eest=1.0e-01 ref=1.1e-09 uP/un=1.0001 minp=5.70e-01 nf=
  s6 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.8 pcg=22 tf=4361 err=2.70e-03 eest=6.9e-01 ref=2.6e-08 uP/un=1.0001 minp=5.70e-01 nf=
  s7 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.1 pcg=23 tf=4389 err=8.00e-03 eest=2.2e+00 ref=2.3e-08 uP/un=1.0000 minp=5.70e-01 nf=
  s8 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.3 pcg=23 tf=4391 err=9.66e-03 eest=6.0e+00 ref=1.8e-08 uP/un=1.0000 minp=5.65e-01 nf=
  s9 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.8 pcg=24 tf=4426 err=3.50e-02 eest=6.3e+00 ref=1.6e-08 uP/un=1.0000 minp=5.29e-01 nf=
  s10 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=8.1 pcg=24 tf=4417 err=4.85e-02 eest=2.4e+01 ref=1.3e-08 uP/un=0.9991 minp=4.06e-01 nf=
## J9a|R1|TGVr_64|x20|prec-heat|n10 | Taylor-Green 64 x20 status nonfinite steps 2 flag None
  s1 m=10 in=25/13/15/15/17/17/17/29/17/32 cg=6.6 pcg=21 tf=729 err=9.70e-04 eest=1.6e-03 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=2 in=100/100 cg=7.3 pcg=23 tf=720 err=6.25e-02 eest=7.7e-01 ref=3.4e-10 uP/un=1.0000 minp=-1.68e-01 nf=
## J9b|R1|TGVr_64|x20|L-frozen|n10 | Taylor-Green 64 x20 status not_converged steps 10 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.6 pcg=21 tf=4052 err=2.49e-05 eest=1.7e-03 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.2 pcg=21 tf=3999 err=6.59e-05 eest=1.5e-02 ref=3.4e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s3 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.0 pcg=21 tf=4080 err=1.42e-04 eest=4.7e-02 ref=4.9e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s4 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.1 pcg=21 tf=4066 err=2.59e-04 eest=1.1e-01 ref=6.1e-10 uP/un=1.0000 minp=5.70e-01 nf=
  s5 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.2 pcg=22 tf=4113 err=3.17e-04 eest=2.2e-01 ref=1.1e-09 uP/un=1.0001 minp=5.70e-01 nf=
  s6 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.1 pcg=22 tf=4086 err=5.87e-04 eest=1.7e-01 ref=2.6e-08 uP/un=1.0001 minp=5.70e-01 nf=
  s7 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.4 pcg=22 tf=4097 err=1.07e-03 eest=3.1e-01 ref=2.3e-08 uP/un=1.0001 minp=5.70e-01 nf=
  s8 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.1 pcg=22 tf=4115 err=3.75e-03 eest=5.3e-01 ref=1.8e-08 uP/un=1.0001 minp=5.66e-01 nf=
  s9 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.1 pcg=23 tf=4091 err=6.34e-03 eest=2.1e+00 ref=1.6e-08 uP/un=1.0001 minp=5.60e-01 nf=
  s10 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.8 pcg=23 tf=4157 err=5.45e-02 eest=2.8e+00 ref=1.4e-08 uP/un=1.0001 minp=4.94e-01 nf=
## J9b|R1|TGVr_64|x20|L-frozen_prec-heat|n10 | Taylor-Green 64 x20 status nonfinite steps 2 flag None
  s1 m=10 in=27/9/10/10/10/10/10/10/11/12 cg=6.7 pcg=21 tf=401 err=1.02e-03 eest=1.7e-03 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=2 in=100/8 cg=7.4 pcg=23 tf=347 err=3.82e-01 eest=7.8e-01 ref=3.4e-10 uP/un=1.0000 minp=-1.68e+01 nf=
## J9c|R1|Q1a_64|x20|w4-poly|n10 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=1 in=27 cg=6.3 pcg=16 tf=125 err=2.58e-07 eest=2.8e-06 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=1 in=82 cg=7.2 pcg=16 tf=352 err=2.16e-06 eest=8.0e-05 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=1 in=5 cg=5.9 pcg=17 tf=35 err=1.00e-05 eest=2.6e-03 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=4 in=44/95/25/100 cg=6.6 pcg=17 tf=1103 err=1.42e-04 eest=6.6e-03 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=1 in=100 cg=6.7 pcg=18 tf=420 err=7.36e-03 eest=4.0e-01 ref=5.3e-10 uP/un=1.0001 minp=-4.25e-01 nf=
## J9c|R1|Q1a_64|x20|prec-heat_w4-poly|n10 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=1 in=3 cg=5.9 pcg=16 tf=20 err=2.55e-07 eest=2.8e-06 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=1 in=5 cg=6.4 pcg=16 tf=25 err=9.02e-07 eest=4.5e-05 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=1 in=5 cg=6.1 pcg=17 tf=25 err=1.31e-05 eest=7.3e-04 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=2 in=5/4 cg=6.5 pcg=18 tf=41 err=2.69e-04 eest=1.4e-02 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=1 in=9 cg=7.1 pcg=18 tf=41 err=6.92e-03 eest=1.6e+00 ref=5.3e-10 uP/un=1.0001 minp=-8.09e-01 nf=
## J9d|R1|Q1a_64|x20|L-frozen_w4-poly|n10 | heater 64 x20 status nonfinite steps 4 flag None
  s1 m=1 in=15 cg=6.0 pcg=16 tf=73 err=2.64e-07 eest=6.0e-06 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=1 in=100 cg=6.1 pcg=16 tf=409 err=1.49e-06 eest=2.1e-04 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=3 in=10/100/22 cg=7.0 pcg=17 tf=545 err=3.32e-05 eest=5.4e-03 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=1 in=100 cg=6.0 pcg=18 tf=404 err=3.29e-03 eest=1.4e-01 ref=5.1e-10 uP/un=1.0001 minp=-1.05e-01 nf=
## J9d|R1|Q1a_64|x20|L-frozen_prec-heat_w4-poly|n10 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=1 in=4 cg=6.2 pcg=16 tf=19 err=2.56e-07 eest=6.0e-06 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=1 in=3 cg=5.6 pcg=16 tf=16 err=8.81e-07 eest=9.5e-05 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=1 in=3 cg=5.1 pcg=16 tf=16 err=8.45e-06 eest=1.4e-03 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=2 in=4/4 cg=6.4 pcg=17 tf=33 err=1.48e-04 eest=2.0e-02 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=1 in=5 cg=7.3 pcg=18 tf=22 err=4.12e-03 eest=4.6e-01 ref=5.3e-10 uP/un=1.0001 minp=-2.66e-02 nf=
## J9a|R1|Q1a_64|x20|base|n10 | heater 64 x20 status nonfinite steps 6 flag None
  s1 m=2 in=27/100 cg=6.9 pcg=16 tf=543 err=2.57e-07 eest=1.3e-07 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=2 in=92/100 cg=7.2 pcg=16 tf=822 err=8.99e-07 eest=2.0e-06 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=10 in=7/100/100/100/100/100/100/100/100/100 cg=5.3 pcg=17 tf=3725 err=7.37e-06 eest=3.1e-05 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=10 in=6/100/100/100/100/100/100/100/100/100 cg=6.4 pcg=17 tf=3773 err=1.85e-05 eest=1.8e-04 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=9 in=100/28/42/40/30/36/66/30/38 cg=6.7 pcg=18 tf=1758 err=2.08e-04 eest=5.2e-04 ref=5.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s6 m=1 in=100 cg=7.1 pcg=18 tf=434 err=4.65e-03 eest=1.7e-02 ref=5.4e-10 uP/un=1.0001 minp=-4.21e-01 nf=
## J9a|R1|Q1a_64|x20|prec-heat|n10 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=2 in=4/4 cg=6.2 pcg=16 tf=39 err=2.57e-07 eest=1.3e-07 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=1 in=5 cg=6.5 pcg=16 tf=25 err=9.01e-07 eest=2.0e-06 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=3 in=5/7/4 cg=7.0 pcg=16 tf=69 err=1.29e-05 eest=3.1e-05 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=3 in=5/4/4 cg=6.4 pcg=17 tf=57 err=2.58e-04 eest=6.1e-04 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=1 in=6 cg=7.5 pcg=18 tf=28 err=7.07e-03 eest=6.4e-02 ref=5.3e-10 uP/un=1.0001 minp=-2.45e-02 nf=
## J9b|R1|Q1a_64|x20|L-frozen|n10 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=2 in=17/99 cg=6.6 pcg=16 tf=484 err=2.55e-07 eest=1.8e-07 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=2 in=52/66 cg=7.0 pcg=16 tf=493 err=7.65e-07 eest=2.6e-06 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=10 in=5/100/100/100/100/100/100/100/100/100 cg=5.3 pcg=17 tf=3546 err=6.54e-06 eest=4.0e-05 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=7 in=100/100/100/28/36/42/46 cg=6.6 pcg=17 tf=1798 err=4.37e-05 eest=1.7e-04 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=2 in=100/100 cg=6.9 pcg=18 tf=814 err=2.39e-03 eest=4.0e-03 ref=5.3e-10 uP/un=1.0001 minp=-3.03e-02 nf=
## J9b|R1|Q1a_64|x20|L-frozen_prec-heat|n10 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=2 in=3/4 cg=6.5 pcg=16 tf=32 err=2.55e-07 eest=1.8e-07 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=2 in=3/5 cg=6.3 pcg=16 tf=34 err=7.67e-07 eest=2.6e-06 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=3 in=3/10/4 cg=6.6 pcg=17 tf=67 err=1.01e-05 eest=4.0e-05 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=3 in=4/3/4 cg=6.3 pcg=18 tf=46 err=1.82e-04 eest=6.7e-04 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=1 in=6 cg=7.5 pcg=18 tf=26 err=3.92e-03 eest=4.2e-02 ref=5.3e-10 uP/un=1.0001 minp=-1.84e-02 nf=
## J9c|R1|B2_64|x20|w4-poly|n10 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=14 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9c|R1|B2_64|x20|prec-heat_w4-poly|n10 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=7 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9d|R1|B2_64|x20|L-frozen_w4-poly|n10 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=13 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9d|R1|B2_64|x20|L-frozen_prec-heat_w4-poly|n10 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=7 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9a|R1|B2_64|x20|base|n10 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=14 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9a|R1|B2_64|x20|prec-heat|n10 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=7 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9b|R1|B2_64|x20|L-frozen|n10 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=14 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9b|R1|B2_64|x20|L-frozen_prec-heat|n10 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=6 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9c|R1|TGVr_128|x20|w4-poly|n10 | Taylor-Green 128 x20 status nonfinite steps 6 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.9 pcg=19 tf=3279 err=1.33e-06 eest=6.6e-04 ref=2.8e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s2 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.7 pcg=19 tf=3273 err=3.68e-06 eest=2.0e-03 ref=2.0e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s3 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.6 pcg=19 tf=3276 err=1.09e-05 eest=5.5e-03 ref=1.8e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s4 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.8 pcg=20 tf=3283 err=3.02e-04 eest=2.4e-02 ref=1.6e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s5 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=5.8 pcg=20 tf=3346 err=5.05e-03 eest=8.7e-01 ref=1.6e-10 uP/un=1.0000 minp=5.69e-01 nf=
  s6 m=1 in=100 cg=6.8 pcg=22 tf=352 err=3.79e-02 eest=1.5e+01 ref=1.5e-10 uP/un=1.0000 minp=-9.46e-01 nf=
## J9c|R1|TGVr_128|x20|prec-heat_w4-poly|n10 | Taylor-Green 128 x20 status nonfinite steps 3 flag None
  s1 m=2 in=16/10 cg=7.0 pcg=19 tf=77 err=3.40e-05 eest=6.6e-04 ref=2.8e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s2 m=4 in=28/9/7/7 cg=6.5 pcg=20 tf=144 err=7.35e-03 eest=2.3e-01 ref=2.0e-10 uP/un=1.0000 minp=3.63e-01 nf=
  s3 m=1 in=100 cg=7.9 pcg=23 tf=265 err=6.75e-01 eest=3.6e+02 ref=1.7e-10 uP/un=1.0000 minp=-1.17e+02 nf=
## J9a|R1|TGVr_128|x20|base|n10 | Taylor-Green 128 x20 status not_converged steps 10 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.9 pcg=19 tf=3263 err=5.09e-07 eest=4.7e-05 ref=2.8e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s2 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.8 pcg=19 tf=3262 err=1.23e-06 eest=8.6e-05 ref=2.0e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s3 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.6 pcg=19 tf=3241 err=2.05e-06 eest=1.1e-04 ref=1.8e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s4 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.4 pcg=19 tf=3229 err=2.83e-06 eest=1.3e-04 ref=1.6e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s5 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.3 pcg=19 tf=3233 err=3.75e-06 eest=1.6e-04 ref=1.6e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s6 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.4 pcg=19 tf=3237 err=5.32e-06 eest=2.2e-04 ref=1.5e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s7 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.3 pcg=19 tf=3227 err=7.35e-06 eest=3.0e-04 ref=1.4e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s8 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.3 pcg=19 tf=3229 err=1.05e-05 eest=4.1e-04 ref=1.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s9 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.4 pcg=20 tf=3247 err=1.43e-05 eest=5.4e-04 ref=1.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s10 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.7 pcg=20 tf=3258 err=1.98e-05 eest=8.2e-04 ref=3.2e-10 uP/un=1.0000 minp=5.71e-01 nf=
## J9a|R1|TGVr_128|x20|prec-heat|n10 | Taylor-Green 128 x20 status nonfinite steps 3 flag None
  s1 m=6 in=19/10/8/9/8/9 cg=7.3 pcg=19 tf=183 err=3.42e-05 eest=4.7e-05 ref=2.8e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s2 m=7 in=33/9/7/7/8/8/8 cg=6.3 pcg=20 tf=222 err=7.37e-03 eest=1.1e-02 ref=2.0e-10 uP/un=1.0000 minp=3.69e-01 nf=
  s3 m=1 in=100 cg=8.0 pcg=23 tf=265 err=1.59e-02 eest=7.0e+00 ref=1.7e-10 uP/un=1.0000 minp=-3.39e-01 nf=
## J9b|R1|TGVr_128|x20|L-frozen|n10 | Taylor-Green 128 x20 status not_converged steps 10 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.9 pcg=19 tf=2988 err=5.78e-07 eest=4.7e-05 ref=2.8e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s2 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.8 pcg=19 tf=2988 err=1.47e-06 eest=1.0e-04 ref=2.0e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s3 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.7 pcg=19 tf=2988 err=2.57e-06 eest=1.4e-04 ref=1.8e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s4 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.5 pcg=19 tf=2967 err=3.70e-06 eest=1.8e-04 ref=1.6e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s5 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.2 pcg=19 tf=2957 err=5.36e-06 eest=2.5e-04 ref=1.6e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s6 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.5 pcg=19 tf=2968 err=8.10e-06 eest=3.9e-04 ref=1.5e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s7 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.1 pcg=19 tf=2950 err=1.20e-05 eest=5.8e-04 ref=1.4e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s8 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.4 pcg=20 tf=2968 err=1.87e-05 eest=8.9e-04 ref=1.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s9 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.7 pcg=20 tf=2985 err=2.67e-05 eest=1.4e-03 ref=1.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s10 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.8 pcg=20 tf=2986 err=4.14e-05 eest=2.1e-03 ref=3.2e-10 uP/un=1.0000 minp=5.71e-01 nf=
## J9b|R1|TGVr_128|x20|L-frozen_prec-heat|n10 | Taylor-Green 128 x20 status nonfinite steps 3 flag None
  s1 m=7 in=18/7/7/7/7/7/7 cg=7.2 pcg=19 tf=149 err=3.51e-05 eest=4.7e-05 ref=2.8e-10 uP/un=1.0000 minp=5.72e-01 nf=
  s2 m=10 in=25/6/5/5/5/5/5/5/5/5 cg=6.3 pcg=20 tf=177 err=7.11e-03 eest=1.1e-02 ref=2.0e-10 uP/un=1.0000 minp=3.99e-01 nf=
  s3 m=1 in=100 cg=8.0 pcg=23 tf=231 err=2.38e-02 eest=7.4e+00 ref=1.7e-10 uP/un=1.0000 minp=-7.38e-01 nf=
## J9c|R1|Q1a_128|x20|w4-poly|n10 | heater 128 x20 status nonfinite steps 4 flag None
  s1 m=1 in=20 cg=6.0 pcg=19 tf=76 err=7.52e-08 eest=3.8e-06 ref=2.3e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s2 m=3 in=99/100/100 cg=6.1 pcg=19 tf=961 err=1.53e-06 eest=9.8e-05 ref=3.8e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s3 m=3 in=100/100/44 cg=7.4 pcg=20 tf=807 err=3.29e-05 eest=2.2e-03 ref=4.4e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s4 m=1 in=100 cg=7.3 pcg=21 tf=336 err=1.86e-03 eest=8.0e-02 ref=5.3e-11 uP/un=1.0000 minp=-8.88e-02 nf=
## J9c|R1|Q1a_128|x20|prec-heat_w4-poly|n10 | heater 128 x20 status nonfinite steps 4 flag None
  s1 m=1 in=3 cg=6.6 pcg=19 tf=15 err=7.29e-08 eest=3.8e-06 ref=2.3e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s2 m=1 in=3 cg=5.4 pcg=19 tf=15 err=1.31e-06 eest=8.3e-05 ref=3.8e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s3 m=1 in=3 cg=5.6 pcg=20 tf=15 err=2.95e-05 eest=1.9e-03 ref=4.4e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s4 m=1 in=4 cg=7.6 pcg=21 tf=17 err=8.11e-04 eest=5.6e-02 ref=5.3e-11 uP/un=1.0000 minp=-1.74e-03 nf=
## J9a|R1|Q1a_128|x20|base|n10 | heater 128 x20 status nonfinite steps 4 flag None
  s1 m=2 in=26/55 cg=5.3 pcg=19 tf=268 err=6.73e-08 eest=1.3e-07 ref=2.3e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s2 m=2 in=10/100 cg=5.3 pcg=19 tf=357 err=1.18e-06 eest=2.6e-06 ref=3.8e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s3 m=9 in=71/100/31/100/100/100/100/100/100 cg=6.9 pcg=20 tf=2599 err=2.48e-05 eest=5.5e-05 ref=4.4e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s4 m=3 in=100/100/100 cg=7.4 pcg=21 tf=983 err=1.38e-03 eest=1.9e-03 ref=5.3e-11 uP/un=1.0000 minp=-3.63e-02 nf=
## J9a|R1|Q1a_128|x20|prec-heat|n10 | heater 128 x20 status nonfinite steps 5 flag None
  s1 m=2 in=3/5 cg=6.6 pcg=19 tf=29 err=6.73e-08 eest=1.3e-07 ref=2.3e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s2 m=2 in=3/5 cg=6.7 pcg=19 tf=29 err=1.18e-06 eest=2.6e-06 ref=3.8e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s3 m=3 in=3/4/3 cg=6.7 pcg=20 tf=36 err=2.50e-05 eest=5.5e-05 ref=4.4e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s4 m=10 in=4/3/2/2/2/2/2/2/2/2 cg=6.9 pcg=21 tf=86 err=7.46e-04 eest=1.8e-03 ref=5.3e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s5 m=0 in= cg=- pcg=22 tf=5 err=1.47e-03 eest=nan ref=6.0e-11 uP/un=1.0000 minp=-9.98e-03 nf=5@f^P f0 c[60, 61, 61]
## J9b|R1|Q1a_128|x20|L-frozen|n10 | heater 128 x20 status nonfinite steps 4 flag None
  s1 m=2 in=10/65 cg=6.3 pcg=19 tf=230 err=5.89e-08 eest=1.7e-07 ref=2.3e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s2 m=2 in=9/85 cg=7.3 pcg=19 tf=291 err=9.70e-07 eest=3.2e-06 ref=3.8e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s3 m=10 in=8/100/46/10/37/18/45/37/9/60 cg=6.9 pcg=20 tf=1115 err=1.99e-05 eest=6.4e-05 ref=4.4e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s4 m=1 in=100 cg=7.6 pcg=21 tf=310 err=1.75e-03 eest=1.9e-03 ref=5.3e-11 uP/un=1.0000 minp=-6.85e-02 nf=
## J9b|R1|Q1a_128|x20|L-frozen_prec-heat|n10 | heater 128 x20 status nonfinite steps 5 flag None
  s1 m=2 in=3/4 cg=6.8 pcg=19 tf=23 err=5.88e-08 eest=1.7e-07 ref=2.3e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s2 m=2 in=3/4 cg=6.5 pcg=19 tf=23 err=9.71e-07 eest=3.2e-06 ref=3.8e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s3 m=4 in=3/3/4/3 cg=7.2 pcg=20 tf=41 err=2.00e-05 eest=6.4e-05 ref=4.4e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s4 m=10 in=4/3/2/2/1/1/1/1/2/3 cg=6.9 pcg=21 tf=70 err=5.79e-04 eest=1.9e-03 ref=5.3e-11 uP/un=1.0000 minp=6.00e-04 nf=
  s5 m=0 in= cg=- pcg=22 tf=5 err=1.32e-03 eest=nan ref=6.0e-11 uP/un=1.0000 minp=-4.90e-03 nf=5@f^P f0 c[60, 61, 61]
## J9c|R1|B2_128|x20|w4-poly|n10 | shocked blast 128 x20 status nonfinite steps 1 flag None
  s1 m=9 in=39/100/100/100/100/100/100/100/88 cg=4.9 pcg=20 tf=2569 err=4.80e-03 eest=1.5e-03 ref=4.3e-07 uP/un=1.0115 minp=-2.48e-03 nf=
## J9c|R1|B2_128|x20|prec-heat_w4-poly|n10 | shocked blast 128 x20 status nonfinite steps 1 flag None
  s1 m=7 in=10/10/9/10/10/10/9 cg=3.3 pcg=20 tf=164 err=4.29e-03 eest=1.5e-03 ref=4.3e-07 uP/un=1.0115 minp=-2.60e-03 nf=
## J9a|R1|B2_128|x20|base|n10 | shocked blast 128 x20 status nonfinite steps 1 flag None
  s1 m=8 in=40/100/100/100/100/100/100/100 cg=4.9 pcg=20 tf=2297 err=4.84e-03 eest=1.5e-03 ref=4.3e-07 uP/un=1.0115 minp=-2.84e-03 nf=
## J9a|R1|B2_128|x20|prec-heat|n10 | shocked blast 128 x20 status nonfinite steps 1 flag None
  s1 m=7 in=10/10/9/10/10/10/9 cg=3.3 pcg=20 tf=164 err=4.29e-03 eest=1.5e-03 ref=4.3e-07 uP/un=1.0115 minp=-2.59e-03 nf=
## J9b|R1|B2_128|x20|L-frozen|n10 | shocked blast 128 x20 status nonfinite steps 1 flag None
  s1 m=9 in=40/100/100/100/100/100/100/100/100 cg=5.5 pcg=20 tf=2420 err=4.73e-03 eest=1.5e-03 ref=4.3e-07 uP/un=1.0115 minp=-2.20e-03 nf=
## J9b|R1|B2_128|x20|L-frozen_prec-heat|n10 | shocked blast 128 x20 status nonfinite steps 1 flag None
  s1 m=6 in=9/9/9/8/8/9 cg=3.3 pcg=20 tf=112 err=4.31e-03 eest=1.5e-03 ref=4.3e-07 uP/un=1.0115 minp=-2.72e-04 nf=
## J9c|R2|TGVr_64|x20|w4-poly|n50 | Taylor-Green 64 x20 status nonfinite steps 2 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.3 pcg=21 tf=4388 err=1.69e-04 eest=1.9e-02 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=2 in=100/100 cg=5.7 pcg=21 tf=911 err=1.26e-01 eest=1.7e+00 ref=3.4e-10 uP/un=1.0000 minp=-9.19e-02 nf=
## J9c|R2|TGVr_64|x20|prec-heat_w4-poly|n50 | Taylor-Green 64 x20 status nonfinite steps 2 flag None
  s1 m=5 in=25/13/15/15/17 cg=6.7 pcg=21 tf=301 err=9.72e-04 eest=1.9e-02 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=1 in=29 cg=7.3 pcg=23 tf=105 err=3.55e-01 eest=1.6e+01 ref=3.4e-10 uP/un=1.0000 minp=-1.38e+01 nf=
## J9c|R2|Q1a_64|x20|w4-poly|n50 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=1 in=25 cg=6.3 pcg=16 tf=118 err=2.65e-07 eest=2.8e-06 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=1 in=38 cg=6.3 pcg=16 tf=170 err=2.52e-06 eest=9.6e-05 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=5 in=100/100/100/40/58 cg=6.2 pcg=17 tf=1650 err=5.60e-05 eest=3.3e-03 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=10 in=100/79/40/16/17/36/19/24/30/18 cg=6.4 pcg=18 tf=1581 err=1.71e-03 eest=7.3e-02 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=0 in= cg=- pcg=19 tf=14 err=3.27e-03 eest=nan ref=5.3e-10 uP/un=1.0002 minp=-2.84e-03 nf=5@f^P f0 c[28, 29, 29]
## J9c|R2|Q1a_64|x20|prec-heat_w4-poly|n50 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=1 in=3 cg=5.9 pcg=16 tf=19 err=2.55e-07 eest=2.8e-06 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=1 in=5 cg=6.4 pcg=16 tf=25 err=9.02e-07 eest=4.5e-05 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=1 in=5 cg=6.2 pcg=16 tf=25 err=1.37e-05 eest=7.3e-04 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=3 in=4/4/3 cg=6.6 pcg=17 tf=52 err=2.87e-04 eest=1.5e-02 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=1 in=8 cg=7.4 pcg=18 tf=36 err=8.34e-03 eest=1.9e+00 ref=5.3e-10 uP/un=1.0001 minp=-5.08e-02 nf=
## J9c|R2|B2_64|x20|w4-poly|n50 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=15 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9c|R2|B2_64|x20|prec-heat_w4-poly|n50 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=8 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9c|R2|Q1a_64|x30|w4-poly|n50 | heater 64 x30 status nonfinite steps 3 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.4 pcg=20 tf=4022 err=9.57e-07 eest=2.1e-05 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=3 in=100/100/100 cg=6.0 pcg=20 tf=1245 err=2.21e-05 eest=6.3e-03 ref=4.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=2 in=100/100 cg=7.2 pcg=21 tf=847 err=5.09e-03 eest=4.9e-01 ref=5.3e-10 uP/un=1.0001 minp=-2.36e-01 nf=
## J9c|R2|Q1a_64|x30|prec-heat_w4-poly|n50 | heater 64 x30 status nonfinite steps 3 flag None
  s1 m=1 in=5 cg=7.3 pcg=20 tf=29 err=9.60e-07 eest=2.1e-05 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=1 in=5 cg=6.9 pcg=20 tf=25 err=1.34e-05 eest=2.1e-03 ref=4.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=1 in=6 cg=7.9 pcg=21 tf=28 err=2.28e-03 eest=3.0e-01 ref=5.3e-10 uP/un=1.0001 minp=-1.11e-02 nf=
## J9a|R2|TGVr_64|x20|base|n50 | Taylor-Green 64 x20 status nonfinite steps 11 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.5 pcg=21 tf=4197 err=1.51e-05 eest=1.6e-03 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.0 pcg=21 tf=4172 err=3.36e-05 eest=5.5e-03 ref=3.4e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s3 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.0 pcg=21 tf=4162 err=6.38e-05 eest=1.2e-02 ref=4.9e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s4 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.0 pcg=21 tf=4172 err=1.58e-04 eest=1.5e-02 ref=6.1e-10 uP/un=1.0000 minp=5.70e-01 nf=
  s5 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.2 pcg=22 tf=4191 err=7.93e-04 eest=1.0e-01 ref=1.1e-09 uP/un=1.0001 minp=5.70e-01 nf=
  s6 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.8 pcg=22 tf=4216 err=2.70e-03 eest=6.9e-01 ref=2.6e-08 uP/un=1.0001 minp=5.70e-01 nf=
  s7 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.1 pcg=23 tf=4245 err=8.00e-03 eest=2.2e+00 ref=2.3e-08 uP/un=1.0000 minp=5.70e-01 nf=
  s8 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.3 pcg=23 tf=4243 err=9.66e-03 eest=6.0e+00 ref=1.8e-08 uP/un=1.0000 minp=5.65e-01 nf=
  s9 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.8 pcg=24 tf=4278 err=3.49e-02 eest=6.3e+00 ref=1.6e-08 uP/un=1.0000 minp=5.29e-01 nf=
  s10 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=8.1 pcg=24 tf=4313 err=5.02e-02 eest=2.4e+01 ref=1.3e-08 uP/un=0.9991 minp=4.06e-01 nf=
  s11 m=1 in=100 cg=9.1 pcg=26 tf=450 err=1.18e+01 eest=2.2e+03 ref=1.0e-08 uP/un=0.9988 minp=-1.82e+05 nf=
## J9a|R2|TGVr_64|x20|prec-heat|n50 | Taylor-Green 64 x20 status nonfinite steps 2 flag None
  s1 m=10 in=25/13/15/15/17/17/17/29/17/32 cg=6.6 pcg=21 tf=740 err=9.70e-04 eest=1.6e-03 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=2 in=100/100 cg=7.3 pcg=23 tf=685 err=6.25e-02 eest=7.7e-01 ref=3.4e-10 uP/un=1.0000 minp=-1.68e-01 nf=
## J9a|R2|Q1a_64|x20|base|n50 | heater 64 x20 status nonfinite steps 6 flag None
  s1 m=2 in=27/100 cg=6.9 pcg=16 tf=543 err=2.57e-07 eest=1.3e-07 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=2 in=93/100 cg=7.1 pcg=16 tf=832 err=9.06e-07 eest=2.0e-06 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=10 in=7/100/100/100/100/100/100/100/100/100 cg=5.3 pcg=17 tf=3810 err=7.01e-06 eest=3.1e-05 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.1 pcg=17 tf=4229 err=1.82e-05 eest=1.5e-04 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=7 in=94/100/65/89/48/44/87 cg=6.6 pcg=17 tf=2245 err=1.97e-04 eest=4.9e-04 ref=5.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s6 m=2 in=100/100 cg=7.1 pcg=18 tf=877 err=1.95e-03 eest=3.5e-02 ref=5.4e-10 uP/un=1.0001 minp=-1.18e-01 nf=
## J9a|R2|Q1a_64|x20|prec-heat|n50 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=2 in=4/4 cg=6.2 pcg=16 tf=38 err=2.57e-07 eest=1.3e-07 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=1 in=5 cg=6.5 pcg=16 tf=25 err=9.00e-07 eest=2.0e-06 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=2 in=5/5 cg=7.0 pcg=17 tf=44 err=1.29e-05 eest=3.1e-05 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=3 in=5/4/4 cg=6.3 pcg=18 tf=58 err=2.60e-04 eest=6.1e-04 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=1 in=6 cg=7.3 pcg=18 tf=28 err=5.70e-03 eest=6.8e-02 ref=5.3e-10 uP/un=1.0001 minp=-5.67e-02 nf=
## J9a|R2|B2_64|x20|base|n50 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=14 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9a|R2|B2_64|x20|prec-heat|n50 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=7 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9a|R2|Q1a_64|x30|base|n50 | heater 64 x30 status nonfinite steps 4 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=5.6 pcg=20 tf=4087 err=9.59e-07 eest=7.1e-07 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.2 pcg=20 tf=4128 err=2.70e-05 eest=1.1e-04 ref=4.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.4 pcg=21 tf=4183 err=5.39e-05 eest=1.3e-02 ref=5.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=2 in=100/100 cg=7.5 pcg=22 tf=855 err=2.63e-03 eest=1.6e-02 ref=6.0e-10 uP/un=1.0001 minp=-1.10e-01 nf=
## J9a|R2|Q1a_64|x30|prec-heat|n50 | heater 64 x30 status nonfinite steps 3 flag None
  s1 m=2 in=6/5 cg=7.3 pcg=20 tf=53 err=9.48e-07 eest=7.1e-07 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=3 in=6/5/8 cg=7.8 pcg=20 tf=80 err=1.32e-05 eest=3.4e-05 ref=4.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=1 in=19 cg=8.3 pcg=21 tf=76 err=2.14e-03 eest=5.3e-03 ref=5.3e-10 uP/un=1.0001 minp=-4.09e-03 nf=
## J9b|R2|TGVr_64|x20|L-frozen|n50 | Taylor-Green 64 x20 status nonfinite steps 11 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.6 pcg=21 tf=3973 err=2.49e-05 eest=1.7e-03 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.2 pcg=21 tf=3962 err=6.59e-05 eest=1.5e-02 ref=3.4e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s3 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.0 pcg=21 tf=3923 err=1.42e-04 eest=4.7e-02 ref=4.9e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s4 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.1 pcg=21 tf=3962 err=2.59e-04 eest=1.1e-01 ref=6.1e-10 uP/un=1.0000 minp=5.70e-01 nf=
  s5 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.2 pcg=22 tf=3959 err=3.17e-04 eest=2.2e-01 ref=1.1e-09 uP/un=1.0001 minp=5.70e-01 nf=
  s6 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.1 pcg=22 tf=4002 err=5.87e-04 eest=1.7e-01 ref=2.6e-08 uP/un=1.0001 minp=5.70e-01 nf=
  s7 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.4 pcg=22 tf=4013 err=1.07e-03 eest=3.1e-01 ref=2.3e-08 uP/un=1.0001 minp=5.70e-01 nf=
  s8 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.1 pcg=22 tf=4055 err=3.75e-03 eest=5.3e-01 ref=1.8e-08 uP/un=1.0001 minp=5.66e-01 nf=
  s9 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.1 pcg=23 tf=4058 err=6.34e-03 eest=2.1e+00 ref=1.6e-08 uP/un=1.0001 minp=5.60e-01 nf=
  s10 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=7.8 pcg=23 tf=4091 err=5.54e-02 eest=2.8e+00 ref=1.4e-08 uP/un=1.0001 minp=4.93e-01 nf=
  s11 m=1 in=100 cg=8.4 pcg=25 tf=425 err=1.43e+06 eest=3.9e+10 ref=7.8e-09 uP/un=0.9998 minp=-1.12e+11 nf=
## J9b|R2|TGVr_64|x20|L-frozen_prec-heat|n50 | Taylor-Green 64 x20 status nonfinite steps 2 flag None
  s1 m=10 in=27/9/10/10/10/10/10/10/11/12 cg=6.7 pcg=21 tf=394 err=1.02e-03 eest=1.7e-03 ref=2.3e-10 uP/un=1.0000 minp=5.71e-01 nf=
  s2 m=2 in=100/8 cg=7.4 pcg=23 tf=346 err=3.82e-01 eest=7.8e-01 ref=3.4e-10 uP/un=1.0000 minp=-1.68e+01 nf=
## J9b|R2|Q1a_64|x20|L-frozen|n50 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=2 in=17/99 cg=6.6 pcg=16 tf=462 err=2.55e-07 eest=1.8e-07 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=2 in=52/66 cg=7.0 pcg=16 tf=482 err=7.65e-07 eest=2.6e-06 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=10 in=5/100/100/100/100/100/100/100/100/100 cg=5.3 pcg=17 tf=3485 err=6.54e-06 eest=4.0e-05 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=8 in=100/100/100/100/20/30/60/33 cg=6.6 pcg=17 tf=2152 err=4.55e-05 eest=1.8e-04 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=1 in=100 cg=6.9 pcg=18 tf=407 err=2.70e-03 eest=4.1e-03 ref=5.3e-10 uP/un=1.0001 minp=-3.16e-02 nf=
## J9b|R2|Q1a_64|x20|L-frozen_prec-heat|n50 | heater 64 x20 status nonfinite steps 5 flag None
  s1 m=2 in=3/4 cg=6.5 pcg=16 tf=31 err=2.55e-07 eest=1.8e-07 ref=3.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=2 in=3/5 cg=6.3 pcg=16 tf=34 err=7.67e-07 eest=2.6e-06 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=3 in=4/5/4 cg=6.6 pcg=16 tf=51 err=1.00e-05 eest=3.9e-05 ref=4.5e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s4 m=3 in=4/3/4 cg=6.3 pcg=17 tf=46 err=1.80e-04 eest=6.6e-04 ref=5.1e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s5 m=1 in=5 cg=7.4 pcg=18 tf=22 err=4.35e-03 eest=4.0e-02 ref=5.3e-10 uP/un=1.0001 minp=-1.16e-02 nf=
## J9b|R2|B2_64|x20|L-frozen|n50 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=13 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9b|R2|B2_64|x20|L-frozen_prec-heat|n50 | shocked blast 64 x20 status nonfinite steps 1 flag expected to fail on positivity
  s1 m=0 in= cg=- pcg=16 tf=6 err=1.29e-01 eest=nan ref=4.6e-06 uP/un=1.2890 minp=-2.95e-01 nf=1@f^P f0 c[15, 27, 29]
## J9b|R2|Q1a_64|x30|L-frozen|n50 | heater 64 x30 status nonfinite steps 3 flag None
  s1 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=4.7 pcg=20 tf=3796 err=9.44e-07 eest=1.3e-06 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=10 in=100/100/100/100/100/100/100/100/100/100 cg=6.6 pcg=21 tf=3888 err=6.52e-05 eest=1.4e-04 ref=4.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=1 in=100 cg=7.5 pcg=22 tf=402 err=2.19e-03 eest=7.2e-02 ref=5.3e-10 uP/un=1.0001 minp=-2.50e-02 nf=
## J9b|R2|Q1a_64|x30|L-frozen_prec-heat|n50 | heater 64 x30 status nonfinite steps 3 flag None
  s1 m=2 in=5/5 cg=7.7 pcg=20 tf=41 err=9.38e-07 eest=1.3e-06 ref=4.3e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s2 m=3 in=5/4/4 cg=7.7 pcg=20 tf=52 err=1.10e-05 eest=4.6e-05 ref=4.9e-10 uP/un=1.0001 minp=6.00e-04 nf=
  s3 m=1 in=5 cg=7.7 pcg=21 tf=23 err=1.86e-03 eest=5.8e-03 ref=5.3e-10 uP/un=1.0001 minp=-1.41e-03 nf=
```
