"""p2d.config -- the ONE configuration of a Part II data campaign (YAML or JSON) plus command-line overrides.

Nothing in the package carries a path, a code tree, a job id, a net checkpoint or hash, a case list, a dt ladder, a
price table, a partition or a resource number: every such value is read from here.

    cfg = load(path, overrides=["protocols.P2.sdiag.every=10", ...])
    cfg.get("a.b.c")                    the value; Refused when missing / a placeholder
    cfg.need(["a.b", "c.d"], stage)     refuse a stage whose keys are missing, placeholders or ambiguous
    cfg.resolved()                      the full resolved dict (written to resolved_config.json at run time)

Refusal rules (exit 2 at the CLI):
  * a key a stage needs is absent, None, or a placeholder (a string starting with PLACEHOLDER_PREFIX, or one of
    PLACEHOLDER_WORDS);
  * an unknown top-level section (typo guard);
  * ambiguity: a case / variant / net name defined twice; a dotted override that names a key path through a non-dict;
    a numeric key given as a string that does not parse; the same input given two ways (both `x` and `x_list`).
YAML note (standing rule): PyYAML reads `5e-3` as a STRING; every numeric read goes through get_float / get_int,
which cast explicitly and refuse what does not parse."""
import copy
import json
import math
import os

PLACEHOLDER_PREFIX = "<FILL"
PLACEHOLDER_WORDS = ("TODO", "TBD", "FILL_ME", "PLACEHOLDER")
SECTIONS = ("campaign", "code", "solver", "cases", "nets", "pricing", "variants", "protocols", "converters",
            "records", "retrain", "resources", "slurm", "schema", "validate", "collect", "assemble", "notes")


class Refused(Exception):
    """missing / placeholder / ambiguous configuration: the stage does not run"""


def _is_placeholder(v):
    if not isinstance(v, str):
        return False
    s = v.strip()
    return s.startswith(PLACEHOLDER_PREFIX) or s.upper() in PLACEHOLDER_WORDS


def _parse_scalar(text):
    """an override value: JSON first (numbers, true/false, lists, dicts, quoted strings), then YAML, then the raw text"""
    try:
        return json.loads(text)
    except ValueError:
        pass
    try:
        import yaml
        v = yaml.safe_load(text)
    except Exception:                                   # noqa: BLE001
        return text
    if isinstance(v, str):                              # YAML reads 5e-3 as a string: a numeric-looking text is a float
        try:
            return float(v)
        except ValueError:
            return v
    return v


def read_file(path):
    with open(path, "r", encoding="utf-8") as fh:
        txt = fh.read()
    if path.lower().endswith(".json"):
        return json.loads(txt)
    import yaml
    return yaml.safe_load(txt)


def apply_override(d, item):
    """'a.b.c=value' -> d['a']['b']['c'] = value (dicts created on the way; a non-dict on the way is refused)"""
    if "=" not in item:
        raise Refused("override %r: expected key.path=value" % item)
    key, val = item.split("=", 1)
    parts = [p for p in key.strip().split(".") if p]
    if not parts:
        raise Refused("override %r: empty key" % item)
    cur = d
    for p in parts[:-1]:
        if isinstance(cur, list):
            if not (p.isdigit() and int(p) < len(cur)):
                raise Refused("override %r: list index %r out of range" % (item, p))
            nxt = cur[int(p)]
        else:
            nxt = cur.get(p)
            if nxt is None:
                nxt = cur[p] = {}
        if not isinstance(nxt, (dict, list)):
            raise Refused("override %r: %r is not a section (ambiguous)" % (item, p))
        cur = nxt
    last = parts[-1]
    if isinstance(cur, list):
        if not (last.isdigit() and int(last) < len(cur)):
            raise Refused("override %r: list index %r out of range" % (item, last))
        cur[int(last)] = _parse_scalar(val.strip())
    else:
        cur[last] = _parse_scalar(val.strip())
    return d


class Config:
    def __init__(self, data, source=None, overrides=()):
        if not isinstance(data, dict):
            raise Refused("config root must be a mapping")
        self.data = data
        self.source = source
        self.overrides = list(overrides)
        self._check_structure()

    # ---------------------------------------------------------------- structure / ambiguity
    def _check_structure(self):
        bad = sorted(k for k in self.data if k not in SECTIONS)
        if bad:
            raise Refused("unknown top-level section(s) %s (allowed: %s)" % (bad, ", ".join(SECTIONS)))
        for sec, key in (("cases", "name"), ("nets", "name")):
            items = self.data.get(sec)
            if isinstance(items, list):
                names = [it.get(key) for it in items if isinstance(it, dict)]
                dup = sorted(set(n for n in names if names.count(n) > 1))
                if dup:
                    raise Refused("%s: name(s) defined twice: %s (ambiguous)" % (sec, dup))
        for sec in ("variants",):
            v = self.data.get(sec)
            if v is not None and not isinstance(v, dict):
                raise Refused("%s must be a mapping name -> definition" % sec)
        self._two_ways(self.data, "")

    def _two_ways(self, d, path):
        if isinstance(d, dict):
            for k in list(d):
                if isinstance(k, str) and k.endswith("_list") and k[:-5] in d:
                    raise Refused("%s%s given two ways (%s and %s): ambiguous" % (path, k[:-5], k[:-5], k))
                self._two_ways(d[k], "%s%s." % (path, k))
        elif isinstance(d, list):
            for i, x in enumerate(d):
                self._two_ways(x, "%s[%d]." % (path, i))

    # ---------------------------------------------------------------- reads
    def has(self, key):
        try:
            v = self._raw(key)
        except KeyError:
            return False
        return v is not None and not _is_placeholder(v)

    def _raw(self, key):
        cur = self.data
        for p in key.split("."):
            if isinstance(cur, dict) and p in cur:
                cur = cur[p]
            elif isinstance(cur, list) and p.isdigit() and int(p) < len(cur):
                cur = cur[int(p)]
            else:
                raise KeyError(key)
        return cur

    def get(self, key, default=KeyError):
        try:
            v = self._raw(key)
        except KeyError:
            if default is KeyError:
                raise Refused("config key %r is missing" % key)
            return default
        if v is None or _is_placeholder(v):
            if default is KeyError:
                raise Refused("config key %r is %s" % (key, "empty" if v is None else "a placeholder (%r)" % v))
            return default
        return v

    def get_float(self, key, default=KeyError):
        v = self.get(key, default)
        if v is default and default is not KeyError:
            return v
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise Refused("config key %r = %r is not a number" % (key, v))
        if math.isnan(x):
            raise Refused("config key %r is NaN" % key)
        return x

    def get_int(self, key, default=KeyError):
        v = self.get(key, default)
        if v is default and default is not KeyError:
            return v
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise Refused("config key %r = %r is not an integer" % (key, v))
        if not f.is_integer():
            raise Refused("config key %r = %r is not an integer" % (key, v))
        return int(f)

    def get_list(self, key, default=KeyError):
        v = self.get(key, default)
        if v is default and default is not KeyError:
            return v
        if not isinstance(v, list):
            raise Refused("config key %r must be a list, got %s" % (key, type(v).__name__))
        bad = [x for x in v if x is None or _is_placeholder(x)]
        if bad:
            raise Refused("config key %r holds placeholder entries %s" % (key, bad))
        return v

    def section(self, key, default=KeyError):
        v = self.get(key, default)
        if v is default and default is not KeyError:
            return v
        if not isinstance(v, dict):
            raise Refused("config key %r must be a mapping" % key)
        return v

    def need(self, keys, stage):
        """refuse the stage unless every key is present and not a placeholder (all problems listed at once)"""
        miss = []
        for k in keys:
            try:
                self.get(k)
            except Refused as ex:
                miss.append(str(ex))
        if miss:
            raise Refused("stage %s refused (config incomplete):\n  - %s" % (stage, "\n  - ".join(miss)))
        return True

    # ---------------------------------------------------------------- named collections
    def case(self, name):
        for c in self.get_list("cases"):
            if c.get("name") == name:
                return c
        raise Refused("case %r is not defined in cases" % name)

    def case_names(self):
        return [c["name"] for c in self.get_list("cases")]

    def net(self, name):
        for n in self.get_list("nets"):
            if n.get("name") == name:
                for k, v in n.items():
                    if v is None or _is_placeholder(v):
                        raise Refused("net %r: key %r is %s" % (name, k, "empty" if v is None else "a placeholder"))
                return n
        raise Refused("net %r is not defined in nets" % name)

    def variant(self, name):
        v = self.section("variants").get(name)
        if not isinstance(v, dict):
            raise Refused("variant %r is not defined in variants" % name)
        return v

    def resolved(self):
        return copy.deepcopy(self.data)

    def placeholders(self):
        """every dotted key that still holds a placeholder (for the README / dry-run listing)"""
        out = []

        def walk(d, path):
            if isinstance(d, dict):
                for k, v in d.items():
                    walk(v, "%s%s." % (path, k))
            elif isinstance(d, list):
                for i, v in enumerate(d):
                    walk(v, "%s%d." % (path, i))
            elif _is_placeholder(d):
                out.append(path[:-1])
        walk(self.data, "")
        return out


def deep_merge(base, over):
    """over on top of base: mappings merged key by key, everything else (lists included) replaced"""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_chain(path, seen=()):
    """a config file, with `extends: <file>` (relative to it) applied first; cycles refused"""
    ap = os.path.abspath(path)
    if ap in seen:
        raise Refused("config extends cycle at %s" % path)
    if not os.path.isfile(ap):
        raise Refused("config file %s does not exist" % path)
    data = read_file(ap)
    if data is None:
        raise Refused("config file %s is empty" % path)
    if not isinstance(data, dict):
        raise Refused("config file %s: the root must be a mapping" % path)
    base = data.pop("extends", None)
    if base:
        b = _read_chain(os.path.join(os.path.dirname(ap), base), seen + (ap,))
        data = deep_merge(b, data)
    return data


def load(path, overrides=()):
    if not path:
        raise Refused("no --config given (the package has no defaults)")
    data = _read_chain(path)
    for item in overrides or ():
        apply_override(data, item)
    return Config(data, source=os.path.abspath(path), overrides=overrides)


def from_dict(d, overrides=()):
    d = copy.deepcopy(d)
    for item in overrides or ():
        apply_override(d, item)
    return Config(d, source=None, overrides=overrides)
