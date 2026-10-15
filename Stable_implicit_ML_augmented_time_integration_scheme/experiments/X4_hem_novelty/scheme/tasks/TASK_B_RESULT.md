# TASK B result (mechanical run, 2026-10-15)

No crashes. All exit codes 0. JAX interpreter: u1venv Windows python (no WSL needed). RAM was above limits at each launch (2.45 GB free at B5 start).

## B1 x4s_checks.py. python, exit 0, wall 75 s. PASS (no crash).
```
K1 {"pe_pfloor": {"hems_source": "numerics", "max_rel_diff_vs_obreshkov": 4.440892098500626e-16, "conditions": {"x0": {"P": 1.0, "W1": 0.5, "W0": 0.5, "Wd": -0.08333333333333333, "Wd0": 0.08333333333333333}, "x0_ok": true, "cubic_exact_all_x": 2.4021478765234757e-16, "quartic_exact_x0": 5.551115123125783e-17, "ok": true}, "pass": true}, "pe_run": {"hems_source": "laneP-verified (numerics file pending)", "max_rel_diff_vs_obreshkov": 1.27675647831893e-15, "conditions": {"x0": {"P": 1.0, "W1": 0.5000000000000002, "W0": 0.4999999999999998, "Wd": -0.08333333333333341, "Wd0": 0.08333333333333319}, "x0_ok": true, "cubic_exact_all_x": 2.2920858100526704e-16, "quartic_exact_x0": 0.0, "ok": true}, "pass": true}}
K3 {"identity_vs_step1_form_max_rel": 5.477164839803703e-14, "quartic_vs_steps2_form_max_rel": 1.1747122044108767e-11, "numerics_EWom_x0_factor": 0.9930408554565018, "pass": true}
K4 scalar x=     0.0 true ['4.83e-06', '1.55e-07', '4.90e-09', '1.54e-10']  emb/true ['1.0075', '0.9998', '0.9963', '0.9946']  bound/true ['1.01', '1', '0.996', '0.995']  7/1440/true ['1.07', '1.04', '1.02', '1.01']
K4 scalar x=    -0.1 true ['5.78e-06', '2.19e-07', '9.02e-09', '4.16e-10']  emb/true ['0.9996', '0.9944', '0.9939', '0.9953']  bound/true ['1.06', '1.05', '1.05', '1.05']  7/1440/true ['1.08', '1.05', '1.04', '1.05']
K4 scalar x=    -1.0 true ['1.03e-05', '5.33e-07', '2.98e-08', '1.75e-09']  emb/true ['0.9780', '0.9850', '0.9912', '0.9952']  bound/true ['1.69', '1.7', '1.71', '1.72']  7/1440/true ['1.53', '1.6', '1.66', '1.7']
K4 scalar x=   -10.0 true ['2.89e-06', '1.67e-07', '9.97e-09', '6.09e-10']  emb/true ['0.9482', '0.9709', '0.9846', '0.9920']  bound/true ['45', '46.1', '46.7', '47.1']  7/1440/true ['38.2', '42.6', '45', '46.4']
K4 scalar x=  -100.0 true ['4.46e-08', '2.59e-09', '1.56e-10', '9.54e-12']  emb/true ['0.9317', '0.9622', '0.9800', '0.9898']  bound/true ['2.81e+04', '2.91e+04', '2.96e+04', '2.99e+04']  7/1440/true ['2.37e+04', '2.68e+04', '2.85e+04', '2.95e+04']
K4 scalar x= -1000.0 true ['4.66e-10', '2.71e-11', '1.63e-12', '1.00e-13']  emb/true ['0.9300', '0.9613', '0.9793', '0.9865']  bound/true ['2.68e+07', '2.77e+07', '2.83e+07', '2.85e+07']  7/1440/true ['2.26e+07', '2.56e+07', '2.72e+07', '2.8e+07']
K4 scalar x= -2000.0 true ['1.17e-10', '6.80e-12', '4.09e-13', '2.49e-14']  emb/true ['0.9299', '0.9612', '0.9795', '0.9957']  bound/true ['2.14e+08', '2.21e+08', '2.26e+08', '2.29e+08']  7/1440/true ['1.8e+08', '2.04e+08', '2.17e+08', '2.26e+08']
K4 pde1d h=0.2000 h|lam|max=   10.4 true 3.07e-04 emb/true 0.9776 cos -1.000000 bound/true 3.26 7/1440/true 2.91
K4 pde1d h=0.1000 h|lam|max=    5.2 true 1.65e-05 emb/true 0.9881 cos -1.000000 bound/true 1.85 7/1440/true 1.76
K4 pde1d h=0.0500 h|lam|max=    2.6 true 6.91e-07 emb/true 0.9936 cos -1.000000 bound/true 1.37 7/1440/true 1.34
K4 pde1d h=0.0250 h|lam|max=    1.3 true 2.51e-08 emb/true 0.9963 cos -1.000000 bound/true 1.17 7/1440/true 1.16
K4 pde1d h=0.0125 h|lam|max=    0.6 true 8.46e-10 emb/true 0.9976 cos -1.000000 bound/true 1.08 7/1440/true 1.08
K2 scalar lam=-1 local ['7.90e-07', '2.42e-08', '7.37e-10', '2.26e-11', '6.99e-13'] ord ['5.03', '5.04', '5.03', '5.02'] | global hems ['4.29e-06', '2.75e-07', '1.73e-08', '1.09e-09', '6.80e-11'] ord ['3.96', '3.99', '4.00', '4.00'] | oracle ['4.11e-06', '2.70e-07', '1.72e-08', '1.08e-09', '6.79e-11'] ord ['3.93', '3.97', '3.99', '4.00']
K2 scalar lam=-100 local ['5.15e-10', '4.45e-11', '2.70e-12', '1.04e-13', '2.78e-15'] ord ['3.53', '4.04', '4.69', '5.23'] | global hems ['5.76e-09', '1.19e-09', '1.75e-10', '1.71e-11', '1.28e-12'] ord ['2.28', '2.76', '3.35', '3.74'] | oracle ['5.76e-09', '1.19e-09', '1.75e-10', '1.71e-11', '1.28e-12'] ord ['2.28', '2.76', '3.35', '3.74']
K2 scalar lam=-10000 local ['7.47e-16', '1.08e-16', '4.29e-16', '1.08e-17', '2.30e-19'] ord ['2.79', '-1.99', '5.30', '5.56'] | global hems ['7.40e-15', '1.97e-15', '5.17e-16', '1.42e-16', '4.75e-17'] ord ['1.91', '1.93', '1.86', '1.58'] | oracle ['7.40e-15', '1.97e-15', '5.17e-16', '1.42e-16', '4.75e-17'] ord ['1.91', '1.93', '1.86', '1.58']
K2 pde1d h|lam|max ['21', '10', '5', '3'] local ['1.29e-08', '4.51e-10', '1.49e-11', '4.77e-13'] ord ['4.83', '4.92', '4.96'] | global hems ['4.01e-07', '2.61e-08', '1.66e-09', '1.05e-10'] ord ['3.94', '3.97', '3.99'] | oracle ['4.00e-07', '2.60e-08', '1.66e-09', '1.05e-10'] ord ['3.94', '3.97', '3.99'] | hems/oracle ['1.004', '1.002', '1.001', '1.000']
K5 {"quadratic_extrapolation_max_abs": 1.7763568394002505e-15, "uP_exact_on_t^k_k<=2_all_x_max_rel": 2.220446049250313e-16, "exact_pass": true}
K5 mirror h|lam|max   36.3  |G(uP)|/|G(u_n)| {'hpred': '2.23e-04', 'sbdf2': '3.20e-03', 'u_n': '1.00e+00'}  Newton passes {'hpred': 2.0, 'sbdf2': 2.0, 'u_n': 3.0}
K5 mirror h|lam|max    9.1  |G(uP)|/|G(u_n)| {'hpred': '6.52e-06', 'sbdf2': '1.70e-04', 'u_n': '1.00e+00'}  Newton passes {'hpred': 1.0, 'sbdf2': 1.0, 'u_n': 2.0}
K5 mirror h|lam|max    5.2  |G(uP)|/|G(u_n)| {'hpred': '1.24e-05', 'sbdf2': '5.53e-04', 'u_n': '1.00e+00'}  Newton passes {'hpred': 1.0, 'sbdf2': 1.0, 'u_n': 2.0}
K4 max emb/true over the scalar grid (finite): 1.0075319307691264
```

## B2 x4s_deg3_checks.py. python, exit 0, wall 2 s. PASS = true.
```
D1_two_step {"cubic_exact_all_x": 2.375724155434863e-16, "quartic_exact_x0": 1.1102230246251568e-16, "ok": true}
D1_hems {"x0": {"P": 1.0, "W1": 0.5, "W0": 0.5, "Wd": -0.08333333333333333, "Wd0": 0.08333333333333333}, "x0_ok": true, "cubic_exact_all_x": 2.445878904700098e-16, "quartic_exact_x0": 5.551115123125783e-17, "ok": true}
D2_taylor_checks {"P_minus_T4(E e^x)_max": 1.0408340855860843e-17, "x0_values": {"Wnp1": 0.6041666666666666, "Wn": 0.4166666666666667, "Wnm1": -0.020833333333333332, "Wd": -0.125}, "x0_max_dev": 0.0, "joint_low_coeff_max": 1.1102230246251565e-16, "E_from_poles_vs_stored_max": 1.1102230246251565e-16, "E_from_poles_imag_max": 0.0, "pass": true}
D3 {"max_abs_R_neg_axis": 1.0, "max_abs_R_imag_axis": 1.0000000000000002, "min_pole_re": 1.8510930011223072, "ok": true}
D4 {"neg_axis_real_algebra_max_rel": 2.98086862230084e-13, "imag_axis_pair_identity_max_rel": 3.2731101343066005e-13, "ok": true}
D5 {"sup_PE_minus_exp_deg3": 0.011922293726502966, "sup_PE_minus_exp_locked": 0.0001469403720816607}
PASS true
```

## B3 x4s_p9.py. python, exit 0, wall 227 s.
```
P9 roots {"alpha": [0.3020833333333333, 0.18369991758904586], "claimed": [0.3021, 0.1836], "abs_dev_from_claim": [1.666666666666483e-05, 9.99175890458448e-05], "factorisation_max_rel": 1.1102230246251565e-16, "partial_fraction_max_abs": 8.777083671441753e-17, "pass": true}
```
Table (kappa, x_max, acoustic CFL; per arm outer vectors / tangent products / final_rel_max). The json has no nu field.
```
kappa | x_max | acCFL | arm: outer/tangent/final_rel_max
0.0 0.0 10.0 heat_only: 100/200/6.87e-01; p9_exact: 1/2/3.17e-15; p9_exact_heat_last: 1/2/3.54e-15; p9_gmres5: 24.6667/296/2.61e-03; p9_gmres10: 5.66667/124.667/2.91e-03; p9_gmres20: 2/78/6.93e-04
0.0 0.0 50.0 heat_only: 100/200/5.85e-01; p9_exact: 1/2/6.18e-14; p9_exact_heat_last: 1/2/5.88e-14; p9_gmres5: 100/1200/6.30e-01; p9_gmres10: 100/2200/3.90e-01; p9_gmres20: 25.3333/1064/2.76e-03
0.0 0.0 100.0 heat_only: 100/200/6.32e-01; p9_exact: 1/2/2.19e-13; p9_exact_heat_last: 1/2/3.83e-13; p9_gmres5: 100/1200/6.16e-01; p9_gmres10: 100/2200/4.48e-01; p9_gmres20: 33.6667/1414/2.86e-03
0.0 0.0 120.0 heat_only: 100/200/6.83e-01; p9_exact: 1/2/2.20e-13; p9_exact_heat_last: 1/2/2.45e-13; p9_gmres5: 100/1200/6.48e-01; p9_gmres10: 100/2200/5.76e-01; p9_gmres20: 62.3333/2618/3.93e-03
0.0 0.0 150.0 heat_only: 100/200/6.02e-01; p9_exact: 1/2/4.32e-13; p9_exact_heat_last: 1/2/5.48e-13; p9_gmres5: 100/1200/6.76e-01; p9_gmres10: 100/2200/4.66e-01; p9_gmres20: 59.3333/2492/2.97e-03
0.0 0.0 200.0 heat_only: 100/200/6.45e-01; p9_exact: 1/2/5.01e-13; p9_exact_heat_last: 1/2/5.69e-13; p9_gmres5: 100/1200/6.62e-01; p9_gmres10: 100/2200/1.37e-01; p9_gmres20: 52.6667/2212/2.70e-03
0.0002 0.43271897842100054 10.0 heat_only: 100/200/6.48e-01; p9_exact: 3/6/2.02e-03; p9_exact_heat_last: 3/6/2.07e-04; p9_gmres5: 32.3333/388/2.81e-03; p9_gmres10: 6/132/2.62e-03; p9_gmres20: 3/123.333/2.04e-03
0.0002 2.1635948921050026 50.0 heat_only: 100/200/5.22e-01; p9_exact: 7.33333/14.6667/2.62e-03; p9_exact_heat_last: 4/8/2.94e-03; p9_gmres5: 100/1200/7.36e-01; p9_gmres10: 100/2200/7.92e-01; p9_gmres20: 100/4200/7.87e-01
0.0002 4.327189784210005 100.0 heat_only: 100/200/6.66e-01; p9_exact: 11.6667/23.3333/2.60e-03; p9_exact_heat_last: 7/14/1.57e-03; p9_gmres5: 100/1200/7.39e-01; p9_gmres10: 100/2200/8.92e-01; p9_gmres20: 100/4200/9.11e-01
0.0002 5.192627741052006 120.0 heat_only: 100/200/7.00e-01; p9_exact: 12.6667/25.3333/2.98e-03; p9_exact_heat_last: 7.66667/15.3333/2.76e-03; p9_gmres5: 100/1200/7.44e-01; p9_gmres10: 100/2200/8.70e-01; p9_gmres20: 100/4200/8.91e-01
0.0002 6.490784676315008 150.0 heat_only: 100/200/6.19e-01; p9_exact: 16.6667/33.3333/2.53e-03; p9_exact_heat_last: 9/18/2.35e-03; p9_gmres5: 100/1200/7.82e-01; p9_gmres10: 100/2200/8.89e-01; p9_gmres20: 100/4200/9.32e-01
0.0002 8.65437956842001 200.0 heat_only: 100/200/6.90e-01; p9_exact: 19.3333/38.6667/2.67e-03; p9_exact_heat_last: 11.3333/22.6667/2.88e-03; p9_gmres5: 100/1200/7.91e-01; p9_gmres10: 100/2200/8.54e-01; p9_gmres20: 100/4200/9.22e-01
0.002 4.327189784210005 10.0 heat_only: 100/200/8.55e-01; p9_exact: 32.3333/64.6667/2.91e-03; p9_exact_heat_last: 7/14/2.53e-03; p9_gmres5: 100/1200/9.01e-01; p9_gmres10: 90.3333/1987.33/2.96e-03; p9_gmres20: 34.3333/1342.67/2.91e-03
0.002 21.635948921050026 50.0 heat_only: 100/200/6.71e-01; p9_exact: 100/200/7.45e-01; p9_exact_heat_last: 100/200/1.58e-01; p9_gmres5: 100/1200/9.60e-01; p9_gmres10: 100/2200/9.66e-01; p9_gmres20: 100/4200/9.59e-01
0.002 43.27189784210005 100.0 heat_only: 100/200/6.81e-01; p9_exact: 100/200/9.24e-01; p9_exact_heat_last: 100/200/2.90e-01; p9_gmres5: 100/1200/9.79e-01; p9_gmres10: 100/2200/9.52e-01; p9_gmres20: 100/4200/9.78e-01
0.002 51.92627741052006 120.0 heat_only: 100/200/7.24e-01; p9_exact: 100/200/9.70e-01; p9_exact_heat_last: 100/200/2.67e-01; p9_gmres5: 100/1200/9.58e-01; p9_gmres10: 100/2200/9.67e-01; p9_gmres20: 100/4200/9.46e-01
0.002 64.90784676315008 150.0 heat_only: 100/200/7.09e-01; p9_exact: 100/200/9.39e-01; p9_exact_heat_last: 100/200/3.12e-01; p9_gmres5: 100/1200/9.75e-01; p9_gmres10: 100/2200/9.69e-01; p9_gmres20: 100/4200/9.47e-01
0.002 86.5437956842001 200.0 heat_only: 100/200/7.86e-01; p9_exact: 100/200/9.71e-01; p9_exact_heat_last: 100/200/3.35e-01; p9_gmres5: 100/1200/9.60e-01; p9_gmres10: 100/2200/9.73e-01; p9_gmres20: 100/4200/9.48e-01
```

## B4 x4s_check_off.py. python, exit 0, wall 43 s.
pass:true count = 31; pass:false count = 0
```
STATIC OFF CHECK x4s PASS
```

## B5 x4s_toy.py. u1venv python, exit 0, wall 1025 s.
```
TOY X4S PASS
TGVm_64 base_vs_base2 True base_vs_off_mod True
  embnd | pass=True | laws=True | n_e_emb=9 | all_e_emb_finite=true | carried_Jfn_emb_on_steps_with_un2=true
  embest | pass=True | laws=True | n_e_emb=9 | all_e_emb_finite=true | carried_Jfn_emb_on_steps_with_un2=true
  hems | pass=True | laws=True | n_ramp_steps=0
  hems+embest | pass=True | laws=True | n_e_emb=9 | all_e_emb_finite=true | carried_Jfn_emb_on_steps_with_un2=true | n_ramp_steps=0
  hpred | pass=True | laws=True | G0_per_step=[1.1990046528342003e-09, 2.6165319559948654e-09, 2.0420597180220085e-08, 1.6252155529536394e-07, 8.08778891428276e-08, 5.36993039372227e-08] | G0_base=[2.6702814506232465e-07, 2.9340751931880054e-06, 1.1803015710443729e-05, 4.7140630211293164e-05, 2.3473094923507555e-05, 1.559158921889958e-05]
  hpred+embnd | pass=True | laws=True | n_e_emb=9 | all_e_emb_finite=true | carried_Jfn_emb_on_steps_with_un2=true | G0_per_step=[1.1990046528342003e-09, 2.6165319559948654e-09, 2.0420597180220085e-08, 1.6252155529536394e-07, 8.08778891428276e-08, 5.36993039372227e-08] | G0_base=[2.6702814506232465e-07, 2.9340751931880054e-06, 1.1803015710443729e-05, 4.7140630211293164e-05, 2.3473094923507555e-05, 1.559158921889958e-05]
  edeg3 | pass=True | laws=True | set="pe_deg3"
  edeg3+hems | pass=True | laws=True | set="pe_deg3" | n_ramp_steps=0
  p9pc | pass=True | laws=True | end_state_rel_diff_vs_base=0.0 | outer_vectors_per_step=[2, 2, 3, 3, 3, 4] | outer_vectors_per_step_base=[2, 2, 3, 3, 3, 4] | p9_inner_its_per_step=[null, null, null, null, null, null] | p9_tangents_per_step=[null, null, null, null, null, null]
  p9pc20 | pass=True | laws=True | end_state_rel_diff_vs_base=0.0 | outer_vectors_per_step=[2, 2, 3, 3, 3, 4] | outer_vectors_per_step_base=[2, 2, 3, 3, 3, 4] | p9_inner_its_per_step=[null, null, null, null, null, null] | p9_tangents_per_step=[null, null, null, null, null, null]
Q1a_128 base_vs_base2 True base_vs_off_mod True
  embnd | pass=True | laws=True | n_e_emb=12 | all_e_emb_finite=true | carried_Jfn_emb_on_steps_with_un2=true
  embest | pass=True | laws=True | n_e_emb=12 | all_e_emb_finite=true | carried_Jfn_emb_on_steps_with_un2=true
  hems | pass=True | laws=True | n_ramp_steps=0
  hems+embest | pass=True | laws=True | n_e_emb=12 | all_e_emb_finite=true | carried_Jfn_emb_on_steps_with_un2=true | n_ramp_steps=0
  hpred | pass=True | laws=True | G0_per_step=[1.1990046528342003e-09, 2.6165319559948654e-09, 2.0420597180220085e-08, 1.6252155541039726e-07, 8.087788912153869e-08, 5.369930399819569e-08] | G0_base=[2.6702814506232465e-07, 2.9340751931880054e-06, 1.1803015710443729e-05, 4.7140630211272944e-05, 2.3473094923443638e-05, 1.559158921943997e-05]
  hpred+embnd | pass=True | laws=True | n_e_emb=9 | all_e_emb_finite=true | carried_Jfn_emb_on_steps_with_un2=true | G0_per_step=[1.1990046528342003e-09, 2.6165319559948654e-09, 2.0420597180220085e-08, 1.6252155541039726e-07, 8.087788912153869e-08, 5.369930399819569e-08] | G0_base=[2.6702814506232465e-07, 2.9340751931880054e-06, 1.1803015710443729e-05, 4.7140630211272944e-05, 2.3473094923443638e-05, 1.559158921943997e-05]
  edeg3 | pass=True | laws=True | set="pe_deg3"
  edeg3+hems | pass=True | laws=True | set="pe_deg3" | n_ramp_steps=0
  p9pc | pass=True | laws=True | end_state_rel_diff_vs_base=0.0 | outer_vectors_per_step=[2, 2, 3, 3, 3, 3] | outer_vectors_per_step_base=[2, 2, 3, 3, 3, 3] | p9_inner_its_per_step=[null, null, null, null, null, null] | p9_tangents_per_step=[null, null, null, null, null, null]
  p9pc20 | pass=True | laws=True | end_state_rel_diff_vs_base=0.0 | outer_vectors_per_step=[2, 2, 3, 3, 3, 3] | outer_vectors_per_step_base=[2, 2, 3, 3, 3, 3] | p9_inner_its_per_step=[null, null, null, null, null, null] | p9_tangents_per_step=[null, null, null, null, null, null]
```
Note: p9pc and p9pc20 show end_state_rel_diff_vs_base = 0.0, outer vectors identical to base, and inner its / tangents null. P9 looks inert in the toy (same as base). Not investigated.

## B6 e36_lap.py idS TGVm_64 x10. u1venv python, exit 0, wall 546 s.
Fingerprints bitwise equal to E35 TGVm_64_x10_a.json: YES. Bitwise equal to E36 idS_TGVm_64_x10.json: YES. Steps: 3 (3 fingerprints each). Differing keys: none. Log: IDRUN TGVm_64 x10 base: 3 steps, status ok, laws [True, True, True], peak 1.55 GB.
