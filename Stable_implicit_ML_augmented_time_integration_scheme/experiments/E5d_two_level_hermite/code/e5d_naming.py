"""E5d configuration names.  Pure python (no jax): imported by E5's planner on the ORCD login node."""
Q0 = 29 / 48


def d_cfg_name(c):
    s = "E5d_%s" % c["prec"]
    if c["prec"] in ("M8a", "M8b"):
        s += "_%s" % c["stencil"]
    if c.get("flux"):
        s += "_%s" % c["flux"]
    if c.get("flow_c") is not None and abs(c["flow_c"] - Q0) > 1e-15:
        s += "_c%.4g" % c["flow_c"]
    o = c.get("outer", "fgmres")
    s += "__%s%s" % (o, ("%d" % c["restart"]) if o != "bicgstab" else "")
    if o == "gcrodr":
        s += "k%d" % c["k"]
    s += ("_eta%g" % c["eta"]) if c.get("eta") is not None else ("_tol%.0e" % c["tol"])
    fd = c.get("fd")
    if fd and fd.get("mode", "none") != "none":
        s += "__fd-%s-%s-%g" % (fd["mode"], fd.get("kind", "one"), fd["eps"])
    return s
