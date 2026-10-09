"""PART_L: Crossref bibliographic search -> top hits (DOI, authors, title, venue, year). Usage: python crossref_search.py "query" [rows]"""
import sys, json, urllib.request, urllib.parse, time
UA = {"User-Agent": "E13-PART_L literature check (mailto:research@example.org)"}
q = sys.argv[1]; rows = int(sys.argv[2]) if len(sys.argv) > 2 else 4
for k in range(6):
    try:
        url = "https://api.crossref.org/works?rows=%d&query.bibliographic=%s" % (rows, urllib.parse.quote(q))
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
            items = json.loads(r.read().decode())["message"]["items"]; break
    except Exception as e:
        time.sleep(3 * 2 ** k)
for m in items:
    au = "; ".join(a.get("family", "") for a in m.get("author", []))
    yr = (m.get("issued") or {}).get("date-parts", [[None]])[0][0]
    print(f"  {m['DOI']} | {au} | {' '.join(m.get('title',[]))[:110]} | {' '.join(m.get('container-title',[]))} {m.get('volume')} ({yr})")
