"""Shared helpers for the E15 laptop analysis (read-only access to the fetched copies)."""
import json, os, glob
LP = chr(92)*2 + "?" + chr(92)
SCR = r"C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\4170e779-e36e-4155-92a6-68474833f330\scratchpad"
RES = LP + os.path.join(SCR, "sup", "f2", "E15_final_config_validation", "results")
REPO = r"C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme"
E12RES = LP + os.path.join(REPO, "experiments", "E12_cheap_variant_decisive", "results_orcd_20261008")

def entry(eid, base=RES):
    p = os.path.join(base, "entries", eid.replace("|", "__") + ".json")
    return json.load(open(p))

def row(eid, base=RES):
    try:
        return entry(eid, base)["row"]
    except FileNotFoundError:
        return None

def steps(eid):
    d = os.path.join(RES, "steps", eid.replace("|", "__"))
    fs = sorted(os.listdir(d))
    return [json.load(open(os.path.join(d, f))) for f in fs]

def plan(case, base=RES):
    return json.load(open(os.path.join(base, "plan_%s.json" % case)))
