"""PART_L: fetch Crossref record (+ OpenAlex abstract) for each DOI; save JSON; print compact record.
Usage: python crossref_check.py out.json DOI [DOI ...]   (appends/updates out.json)"""
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import sys, json, urllib.request, urllib.error, urllib.parse, os, time
UA = {"User-Agent": "E13-PART_L literature check (mailto:research@example.org)"}
def get(url, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and k < tries - 1:
                time.sleep(3 * 2 ** k); continue
            raise
def abstract_from_openalex(doi):
    try:
        w = get("https://api.openalex.org/works/doi:" + urllib.parse.quote(doi))
    except Exception as e:
        return None, None
    inv = w.get("abstract_inverted_index")
    oa = (w.get("open_access") or {}).get("oa_url")
    if not inv: return None, oa
    pos = {}
    for word, idx in inv.items():
        for i in idx: pos[i] = word
    return " ".join(pos[i] for i in sorted(pos)), oa
out = sys.argv[1]
db = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}
for doi in sys.argv[2:]:
    try:
        m = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))["message"]
    except Exception as e:
        print(f"### {doi}: CROSSREF FAIL {e}", flush=True); db[doi] = {"error": str(e)}; continue
    auth = "; ".join(f"{a.get('given','')} {a.get('family','')}".strip() for a in m.get("author", [])) or \
           "; ".join(e.get("name","") for e in m.get("editor", []))
    yr = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts", [[None]])[0][0]
    rec = dict(doi=doi, type=m.get("type"), authors=auth, title=" ".join(m.get("title", [])),
               container=" ".join(m.get("container-title", [])), volume=m.get("volume"), issue=m.get("issue"),
               page=m.get("page"), year=yr, issued=m.get("issued", {}).get("date-parts"), publisher=m.get("publisher"))
    ab, oa = abstract_from_openalex(doi)
    rec["abstract_openalex"] = ab; rec["oa_url"] = oa
    db[doi] = rec
    print(f"### {doi} [{rec['type']}] {auth} | {rec['title']} | {rec['container']} {rec['volume']}({rec['issue']}) {rec['page']} ({yr}) | OA: {oa} | abs: {'yes' if ab else 'no'}", flush=True)
    json.dump(db, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)  # checkpoint after every DOI
    time.sleep(1.5)
