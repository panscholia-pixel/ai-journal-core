import sys, os, gzip, json, glob, time, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from scipy.stats import spearmanr
from c15_pipeline import C15Predictor
A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
TY = int(A.get("--test_year", 2011)); USE_SPEC = A.get("--spec", "0") == "1"
def load():
    rows, seen = [], set()
    for fn in sorted(glob.glob("data/cite15_raw_*.jsonl.gz")):
        for l in gzip.open(fn, "rt"):
            w = json.loads(l)
            if w["id"] in seen or not w.get("abstract"): continue
            seen.add(w["id"]); y0 = w["publication_year"]
            late = sum(c["cited_by_count"] for c in (w.get("counts_by_year") or []) if c["year"] > y0 + 15)
            w["c15"] = max(0, (w.get("cited_by_count") or 0) - late); rows.append(w)
    rows.sort(key=lambda w: w["id"]); return rows
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:5.0f}s]", *x, flush=True)
rows = load()
emb = None
if USE_SPEC:
    E = np.load("data/specter2_emb.npy").astype(np.float32); ids = json.load(open("data/specter2_ids.json")); pos = {e: i for i, e in enumerate(ids)}
    emb = np.stack([E[pos[w["id"]]] for w in rows]); del E
tr = [i for i, w in enumerate(rows) if w["publication_year"] < TY]; te = [i for i, w in enumerate(rows) if w["publication_year"] == TY]
P = C15Predictor(use_spec=USE_SPEC); P.n_iter = int(A.get("--iters", 600))
P.fit([rows[i] for i in tr], None if emb is None else emb[tr], log=log)
out = P.predict([rows[i] for i in te], None if emb is None else emb[te])
p = np.log1p([o["pred_citations_15y"] for o in out]); t = np.log1p([rows[i]["c15"] for i in te])
cov = np.mean([o["interval80"][0] <= rows[i]["c15"] <= o["interval80"][1] for o, i in zip(out, te)])
log("spearman", round(float(spearmanr(p, t)[0]), 4), "r2_log", round(float(1 - ((p - t) ** 2).mean() / t.var()), 4),
    "mae_log", round(float(np.abs(p - t).mean()), 4), "interval80_coverage", round(float(cov), 4))
if A.get("--save"):
    pickle.dump(P, open(A["--save"], "wb")); log("saved", A["--save"])
