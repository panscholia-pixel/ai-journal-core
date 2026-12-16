"""Fetch a random sample of 2008-2011 math/CS works from OpenAlex with the 15-year citation label."""
import json, gzip, time, urllib.request, urllib.parse, sys
SEL = "id,title,publication_year,publication_date,abstract_inverted_index,authorships,primary_location,referenced_works_count,cited_by_count,counts_by_year,primary_topic,type,language,open_access,institutions_distinct_count,countries_distinct_count"
seeds = range(int(sys.argv[1]), int(sys.argv[2]))
out = gzip.open(f"data/cite15_raw_{sys.argv[1]}.jsonl.gz", "wt"); cost = 0.0; n = 0
def deinv(inv):
    if not inv: return ""
    return " ".join(w for _, w in sorted((p, w) for w, ps in inv.items() for p in ps))
for seed in seeds:
    for page in range(1, 51):
        q = urllib.parse.urlencode({"filter": "publication_year:2008-2011,primary_topic.field.id:17|26,has_abstract:true",
                                    "sample": 10000, "seed": seed, "per-page": 200, "page": page, "select": SEL})
        for att in range(6):
            try:
                d = json.load(urllib.request.urlopen(urllib.request.Request("https://api.openalex.org/works?" + q,
                              headers={"User-Agent": "ai-journal-research-client"}), timeout=90)); break
            except Exception as ex:
                print("retry", seed, page, ex, file=sys.stderr, flush=True); time.sleep(5 * (att + 1))
        else:
            raise SystemExit("failed")
        cost += d["meta"].get("cost_usd", 0) or 0
        for w in d["results"]:
            w["abstract"] = deinv(w.pop("abstract_inverted_index", None))[:3000]
            out.write(json.dumps(w) + "\n"); n += 1
        if not d["results"]: break
        time.sleep(0.11)
    print("seed", seed, "rows", n, "cost", round(cost, 4), flush=True)
out.close()
