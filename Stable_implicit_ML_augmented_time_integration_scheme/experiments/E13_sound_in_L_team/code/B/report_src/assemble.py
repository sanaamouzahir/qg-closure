"""PART_B report assembler: report_src/PART_B_template.md + results/B/tables_base.md (+ report_src/u7.md)
-> report/parts/PART_B.md.  Markers in the template: {{CELLS}}, {{ORDER}}, {{FAILS}}, {{U7}}; optional {{ORDER_DETAIL}}, {{PROBE}},
{{RULING3}}, {{UNREC3}} from report_src/<NAME>.md (else a "pending" note).
Usage: python assemble.py"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E13 = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
tb = open(os.path.join(E13, "results", "B", "tables_base.md"), encoding="utf-8").read()
i_order = tb.index("### Smooth order problems")
i_fail = tb.index("### Every ruled-rule failure")


def demote(x):          # table headings sit under a section's "9. Full tables" item: ### -> ####, #### -> #####
    return ("\n" + x.strip()).replace("\n#### ", "\n##### ").replace("\n### ", "\n#### ").strip()


parts = {"{{CELLS}}": demote(tb[:i_order]), "{{ORDER}}": demote(tb[i_order:i_fail]), "{{FAILS}}": demote(tb[i_fail:]),
         "{{U7}}": open(os.path.join(HERE, "u7.md"), encoding="utf-8").read().strip()}
for name in ("ORDER_DETAIL", "PROBE", "RULING3", "UNREC3"):     # optional pieces: report_src/<name>.md
    f = os.path.join(HERE, name + ".md")
    parts["{{%s}}" % name] = (open(f, encoding="utf-8").read().strip() if os.path.exists(f) else
                              "(pending: run queued in slot B_probe, code/B/probe_batch_inner.sh; outputs "
                              "results/B/order_detail.json, results/B/threshold_probe_E.json, log logs/B_probe.log)")
t = open(os.path.join(HERE, "PART_B_template.md"), encoding="utf-8").read()
for k, v in parts.items():
    assert k in t, k
    t = t.replace(k, v)
assert "{{" not in t
open(os.path.join(E13, "report", "parts", "PART_B.md"), "w", encoding="utf-8").write(t)
print("written", len(t.splitlines()), "lines")
