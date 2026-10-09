"""PART_L: OpenAlex search to DISCOVER DOIs (verification is done separately against Crossref).
Usage: python openalex_search.py "query" [rows] ..."""
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import sys, json, urllib.request, urllib.parse
UA = {"User-Agent": "E13-PART_L"}
for q in sys.argv[1:]:
    print("==", q)
    url = "https://api.openalex.org/works?per-page=4&search=" + urllib.parse.quote(q)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
            res = json.loads(r.read().decode())["results"]
    except Exception as e:
        print("  FAIL", e); continue
    for w in res:
        au = "; ".join(a["author"]["display_name"] for a in w.get("authorships", [])[:5])
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
        print(f"  {w.get('doi')} | {au} | {(w.get('title') or '')[:100]} | {src} ({w.get('publication_year')}) cit={w.get('cited_by_count')}")
