"""before_42.csv: the stored ('before') side of the 42 runs of over20_per_run.csv that can hold accepted full steps above 20 passes.
Source: herm1d_runs.csv (diagnostics zip of 18 Nov; 1904765 rows = the local per-case JSON, 1906611 rows = derived); over20 bounds."""
import csv, sys
o20 = list(csv.DictReader(open(sys.argv[1])))
runs = {(r['case_id'], int(r['Nt'])): r for r in csv.DictReader(open(sys.argv[2]))}
W = {'F1':'heated rod','F2':'hot spot','F3':'viscous Burgers','F4':'bistable Burgers','F5':'low-Mach gas heating','F6':'advection-diffusion with varying velocity','F7':'Fisher-KPP front','F8':'Buckley-Leverett','F9':'Zeldovich combustion front','F11':'cubic flux transport'}
out = []
for x in o20:
    if x['over20_hi'] in ('0', ''): continue
    r = runs[(x['case_id'], int(x['Nt']))]
    out.append(dict(case_id=x['case_id'], case_words=f"{W[x['family']]}, M {x['M']}", Nt=x['Nt'], job=x['job'], status=r['status'],
                    fallbacks=r['fallbacks'], C=r['cost_after_start'], err_rel_l2=r['err_T_rel_l2'], err_rel_linf=r['err_T_rel_linf'],
                    over20_lo=x['over20_lo'], over20_hi=x['over20_hi'], reject_rate_before=r['rm_m_reject_rate_gt1'],
                    reject_pass_cap_before=r['rm_m_reject_pass_cap'], retries_before=int(float(r['rm_m_retry_uH'] or 0) + float(r['rm_m_retry_uQ'] or 0))))
w = csv.DictWriter(open(sys.argv[3], 'w', newline=''), list(out[0])); w.writeheader(); w.writerows(out)
print(len(out))
