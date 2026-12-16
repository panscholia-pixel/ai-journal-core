"""Corpus expansion: fetch papers that cite corpus nodes (aux neighbours for collaborative filtering).
Usage: .venv/bin/python scripts/fetch_citers.py <page> [max_batches]
Writes data/citers_p{page}.jsonl.gz with id,title,abstract,year,field,refs(only corpus nodes)."""
import json, gzip, time, urllib.request, urllib.parse, sys, urllib.error
page = int(sys.argv[1]); maxb = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
nodes = sorted(json.loads(l)["id"] for l in gzip.open("data/corpus_oa.jsonl.gz", "rt"))
nodeset = set(nodes)
SEL = "id,title,publication_year,abstract_inverted_index,referenced_works,primary_topic"
out = gzip.open(f"data/citers_p{page}.jsonl.gz", "wt"); cost = 0.0; n = 0; calls = 0
def deinv(inv):
    if not inv: return ""
    return " ".join(w for _, w in sorted((p, w) for w, ps in inv.items() for p in ps))
for b in range(0, min(len(nodes), maxb * 100), 100):
    ids = "|".join(nodes[b:b + 100])
    q = urllib.parse.urlencode({"filter": "cites:" + ids, "per-page": 200, "page": page, "select": SEL})
    for att in range(5):
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request("https://api.openalex.org/works?" + q,
                          headers={"User-Agent": "ai-journal-research-client"}), timeout=90)); break
        except urllib.error.HTTPError as ex:
            if ex.code == 429: print("429 budget exhausted -> stop", flush=True); out.close(); raise SystemExit(0)
            print("retry", b, ex, file=sys.stderr, flush=True); time.sleep(5 * (att + 1))
        except Exception as ex:
            print("retry", b, ex, file=sys.stderr, flush=True); time.sleep(5 * (att + 1))
    else:
        continue
    calls += 1; cost += d["meta"].get("cost_usd", 0) or 0
    for w in d["results"]:
        refs = [r.rsplit("/", 1)[-1] for r in (w.get("referenced_works") or [])]
        refs = [r for r in refs if r in nodeset]
        wid = w["id"].rsplit("/", 1)[-1]
        if wid in nodeset or not refs: continue
        pt = w.get("primary_topic") or {}
        out.write(json.dumps({"id": wid, "title": w.get("title") or "", "abstract": deinv(w.get("abstract_inverted_index"))[:3000],
                              "year": w.get("publication_year"), "field": (pt.get("field") or {}).get("display_name"),
                              "refs": refs}) + "\n"); n += 1
    if b // 100 % 20 == 0: print("batch", b // 100, "rows", n, "calls", calls, "cost", round(cost, 4), flush=True)
    time.sleep(0.11)
out.close(); print("done rows", n, "calls", calls, "cost", round(cost, 4), flush=True)
