"""Extract cluster ids (venue, first author) aligned with a feature dump's ids, for cluster-bootstrap significance tests."""
import gzip, json, glob, sys
import numpy as np
D = np.load(sys.argv[1]); ids = D["ids"]; want = set(ids.tolist())
ven, fa = {}, {}
for fn in sorted(glob.glob("data/cite15_raw_*.jsonl.gz")):
    for l in gzip.open(fn, "rt"):
        w = json.loads(l)
        if w["id"] not in want or w["id"] in ven: continue
        s = ((w.get("primary_location") or {}).get("source") or {}).get("id")
        au = w.get("authorships") or []
        ven[w["id"]] = s or ("none:" + w["id"])  # no venue -> its own cluster
        fa[w["id"]] = ((au[0].get("author") or {}).get("id") if au else None) or ("none:" + w["id"])
np.savez(sys.argv[2], ids=ids, venue=np.array([ven.get(i, "none:" + i) for i in ids]), first_author=np.array([fa.get(i, "none:" + i) for i in ids]))
print("done", len(ven), "of", len(ids))
