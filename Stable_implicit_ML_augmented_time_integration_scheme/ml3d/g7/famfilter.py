"""ml3d/g7/famfilter.py -- the FAMILY FILTER of the 3-D lane (Sanaa's final decision, 30 Oct: the slab with pressure,
family SLABp / case SLABprm, is removed from the 3-D lane; the lane keeps H1, Q1a, HOT, TGV, KHr -> the HOT, KH and TGV
families for training).  Ruling (i) of 30 Oct (minimal): the existing out-of-loop nets and the existing in-loop data are
kept; the slab is excluded ONLY from the in-loop N_2 training / validation (train.py, validate.py) and from the NN1
u0-direct cell selection (nn1u_data.select).

One definition, imported by every consumer (L009): DEFAULT_EXCLUDE, parse(), family_of(), keep(), filtered(), stamp().
  * the default EXCLUDES SLABp; '--exclude-families none' includes every family (the pre-30-Oct population);
  * a record's family is its run meta's 'family' (data.iter_passes copies it into every record); a record without one
    is REFUSED, never guessed (L010) -- the case-id prefix is only cross-checked against it;
  * every excluded name must be a family of families.FAMILIES (a typo would otherwise exclude nothing, silently);
  * stamp() is the record of the filter written into every manifest / report / selection that used it."""
FILTER_VERSION = 'g7_family_filter_v1_30oct'
DEFAULT_EXCLUDE = ('SLABp',)
KNOWN = ('KH', 'TGV', 'SLABp', 'HOT')        # = families.FAMILIES keys (asserted in the tests; not imported: families.py
#                                              pulls the S5 context code at import, the filter must stay light)


def parse(arg):
    """'SLABp' / 'SLABp,KH' / 'none' / '' / None (= the default) -> a sorted tuple of excluded families"""
    if arg is None:
        return tuple(sorted(DEFAULT_EXCLUDE))
    s = str(arg).strip()
    if s.lower() == 'none':
        return ()
    out = tuple(sorted({x.strip() for x in s.split(',') if x.strip()}))
    if not out:
        raise ValueError('--exclude-families %r: give family names or none' % arg)
    bad = [x for x in out if x not in KNOWN]
    if bad:
        raise ValueError('--exclude-families: unknown famil%s %s (known: %s)' % ('y' if len(bad) == 1 else 'ies', bad, KNOWN))
    return out


def prefix_family(case):
    """the family named by a case id's prefix (HOT_..., KH_..., SLABp_..., TGV_...); used as a cross-check only"""
    return str(case).split('_')[0]


def family_of(r):
    """the family of a record / cell dict: its 'family' field (refused when missing or not cross-checking with the case
    id prefix, when there is a case id)"""
    f = r.get('family')
    if f is None or f == '':
        raise ValueError('famfilter: a record without its family (case %r, label %r): refused, never guessed' % (
            r.get('case'), r.get('label') or r.get('rung')))
    c = r.get('case')
    if c is not None and prefix_family(c) in KNOWN and prefix_family(c) != f:
        raise ValueError('famfilter: record family %r but case id %r' % (f, c))
    return str(f)


def keep(r, exclude):
    return family_of(r) not in exclude


def filtered(it, exclude, counts=None):
    """the records of an iterator whose family is not excluded; counts (a dict) receives
    {'kept': {split: {family: n}}, 'excluded': {split: {family: n}}}"""
    for r in it:
        k = keep(r, exclude)
        if counts is not None:
            d = counts.setdefault('kept' if k else 'excluded', {}).setdefault(str(r.get('split')), {})
            fam = family_of(r)
            d[fam] = d.get(fam, 0) + 1
        if k:
            yield r


def stamp(exclude, counts=None):
    """the record of the filter (manifest data.family_filter / report family_filter / selection family_filter)"""
    s = dict(version=FILTER_VERSION, exclude=list(exclude), known=list(KNOWN),
             kept_families=[f for f in KNOWN if f not in exclude],
             rule='records / cells whose run-meta family is in exclude are dropped before every other filter '
                  '(Sanaa 30 Oct, ruling (i): slab out of in-loop training / validation and the NN1 cell selection)')
    if counts is not None:
        s['records_read'] = counts
    return s


def same(st, exclude):
    """a stored stamp (or None) names exactly this exclusion; a missing stamp means 'no filter' (exclude ())"""
    got = tuple(sorted((st or {}).get('exclude') or ()))
    return got == tuple(sorted(exclude)) and (st is None or st.get('version') == FILTER_VERSION)
