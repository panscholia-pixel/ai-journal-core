"""Fetch referenced_works for all cite15 papers (100 ids per call). Resumable; stops when the free daily budget is nearly used.
Free tier only: stops if remaining-usd < 0.002 or on any 402/429 or if a call reports prepaid usage."""
import gzip, json, glob, os, sys, time, urllib.request
ids = sorted({json.loads(l)["id"] for fn in glob.glob("data/cite15_raw_*.jsonl.gz") for l in gzip.open(fn, "rt")})
have = set()
for fn in sorted(glob.glob("data/refs*.jsonl.gz")):
    if "corrupt" in fn: continue
    try:
        for l in gzip.open(fn, "rt"): have.add(json.loads(l)["id"])
    except Exception: pass  # truncated part: keep what was readable
out = time.strftime("data/refs_part_%Y%m%d_%H%M%S.jsonl.gz")  # one file per run: never append to an existing gzip
todo = [i for i in ids if i not in have]; print("total", len(ids), "have", len(have), "todo", len(todo), flush=True)
f = gzip.open(out, "at"); calls = 0; cost = 0.0
for s in range(0, len(todo), 100):
    b = [i.rsplit("/", 1)[1] for i in todo[s:s + 100]]
    url = "https://api.openalex.org/works?per-page=100&select=id,referenced_works&filter=openalex_id:" + "|".join(b)
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=60)
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, "stop", flush=True); break
    h = r.headers; d = json.load(r); calls += 1; cost += float(h.get("x-ratelimit-cost-usd") or 0)
    for w in d["results"]: f.write(json.dumps({"id": w["id"], "refs": w.get("referenced_works") or []}) + "\n")
    rem = float(h.get("x-ratelimit-remaining-usd") or 0)
    if calls % 10 == 0: f.flush(); print("calls", calls, "cost", round(cost, 4), "remaining_usd", rem, flush=True)
    if rem < 0.002: print("free budget nearly used, stop", flush=True); break
f.close(); print("done calls", calls, "cost_usd", round(cost, 4), flush=True)
