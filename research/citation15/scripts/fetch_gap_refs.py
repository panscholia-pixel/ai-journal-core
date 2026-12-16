"""Fill reference lists OpenAlex lacks, from other free sources, within their published limits (no key, no e-mail sent).
  crossref      : public pool, list queries 1 req/s, concurrency 1 -> 1.2 s spacing, 20 DOIs per call
  s2            : Semantic Scholar shared anonymous pool; 3 s spacing + long exponential back-off on 429; batch of 200 ids
  opencitations : 180 req/min limit -> 60/min; small residual only (they ask bulk users to take the dumps)
Every row records source, url pattern, licence, fetched_at. One file per run (never appended): data/gap/{source}_{stamp}.jsonl.gz
Stops on 401/402/403. Usage: fetch_gap_refs.py --source=crossref --ids=FILE.json [--max=N]   FILE: [{"id","doi"}...]"""
import sys, json, gzip, time, glob, os, fcntl, urllib.parse, requests
A = dict(a[2:].split("=", 1) for a in sys.argv[1:] if "=" in a); src = A["source"]
os.makedirs("data/gap", exist_ok=True); lk = open(f"data/gap/.{src}.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
have = set()
for fn in glob.glob(f"data/gap/{src}_*.jsonl.gz"):
    try:
        for l in gzip.open(fn, "rt"): have.add(json.loads(l)["id"])
    except EOFError: pass
todo = [r for r in json.load(open(A["ids"])) if r["id"] not in have and (r.get("doi") or src == "s2")]
if "max" in A: todo = todo[:int(A["max"])]
print(src, "todo", len(todo), "have", len(have), flush=True)
CF = dict(crossref=(20, 1.2, "Crossref metadata (facts, free to use)"), s2=(200, 3.0, "Semantic Scholar API licence (attribution, no redistribution)"), opencitations=(1, 1.0, "OpenCitations Index (open data)"))
B, gap, lic = CF[src]; S = requests.Session(); S.headers["User-Agent"] = "citation-research/0.1"; calls = 0; n429 = 0; last = 0.0
def call(method, url, **k):
    global calls, n429, last
    w = 10; t_wait = 0
    while True:
        time.sleep(max(0, gap - (time.time() - last))); last = time.time()
        try: r = S.request(method, url, timeout=90, **k); calls += 1; c = r.status_code
        except requests.RequestException: c = -1
        if c in (401, 402, 403): print("ACCESS/BILLING STOP", c, r.text[:200], flush=True); sys.exit(2)
        if c in (200, 400, 404): return r
        n429 += c == 429
        ra = int(r.headers.get("retry-after", 0) or 0) if c == 429 and str(r.headers.get("retry-after", "")).isdigit() else 0
        if t_wait > 7200: print("gave up after 2 h of back-off", c, flush=True); sys.exit(3)
        z = max(w, ra); time.sleep(z); t_wait += z; w = min(600, w * 2)
out = f"data/gap/{src}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl.gz"; f = gzip.open(out, "wt"); ok = 0; bad = 0
def put(r, refs, extra=None):
    global ok; ok += bool(refs)
    f.write(json.dumps({"id": r["id"], "doi": r.get("doi"), "source": src, "licence": lic, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "refs": refs, **(extra or {})}) + "\n")
def crossref(b):
    """A DOI with odd characters can fail the whole filter: split and retry."""
    global bad
    q = ",".join("doi:" + r["doi"] for r in b if "," not in r["doi"])
    r = call("GET", "https://api.crossref.org/works", params={"filter": q, "select": "DOI,reference,references-count", "rows": len(b)}) if q else None
    if r is None or r.status_code != 200:
        if len(b) == 1: bad += 1; return
        for h in (b[:len(b)//2], b[len(b)//2:]): crossref(h)
        return
    M = {x["DOI"].lower(): x for x in r.json()["message"]["items"]}
    for p in b:
        x = M.get(p["doi"].lower())
        put(p, [{"doi": z.get("DOI"), "title": z.get("article-title") or z.get("volume-title"), "year": z.get("year"), "author": z.get("author"), "text": None if z.get("DOI") else (z.get("unstructured") or "")[:300]} for z in (x or {}).get("reference", [])], {"found": x is not None, "count": (x or {}).get("references-count")})
t0 = time.time()
for s in range(0, len(todo), B):
    b = todo[s:s + B]
    if src == "crossref": crossref(b)
    elif src == "opencitations":
        r = call("GET", "https://api.opencitations.net/index/v2/references/doi:" + urllib.parse.quote(b[0]["doi"], safe="/:;()"))
        if r.status_code == 200: put(b[0], [dict(p.split(":", 1) for p in z["cited"].split() if ":" in p) for z in r.json()])
        else: bad += 1
    else:
        key = lambda r: "DOI:" + r["doi"] if r.get("doi") else "MAG:" + r["id"].rsplit("/W", 1)[1]
        r = call("POST", "https://api.semanticscholar.org/graph/v1/paper/batch", params={"fields": "externalIds,year,references.externalIds,references.title,references.year"}, json={"ids": [key(x) for x in b]})
        if r.status_code != 200: bad += len(b); print("s2", r.status_code, r.text[:200], flush=True); continue
        for p, x in zip(b, r.json()): put(p, [{"title": z.get("title"), "year": z.get("year"), **(z.get("externalIds") or {})} for z in (x or {}).get("references") or []], {"found": x is not None})
    if (s // B) % 25 == 0: f.flush(); print(f"[{time.time()-t0:.0f}s] {min(s+B,len(todo))}/{len(todo)} with_refs {ok} bad {bad} calls {calls} 429s {n429}", flush=True)
f.close(); print("DONE", src, "rows", len(todo), "with_refs", ok, "bad", bad, "calls", calls, "429s", n429, "cost_usd 0", out, flush=True)
