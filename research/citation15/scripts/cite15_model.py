"""15-year citation prediction: text (TF-IDF ridge, OOF) + bibliographic metadata (target encoding, OOF) + GBDT.
Pure Python. Label = citations accumulated by publication_year+15 (exact, from counts_by_year).
Usage: python3 -I scripts/cite15_model.py --test_year=2011 [--feat=all|meta|text] [--trees=300]
"""
import gzip, json, math, os, random, sys, time, collections, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from placement import tokens
from gbdt import GBDT

A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
TEST_YEAR = int(A.get("--test_year", 2011)); FEAT = A.get("--feat", "all"); TAG = A.get("--tag", f"cite15_{FEAT}_{TEST_YEAR}")
t0 = time.time()
def log(*x): print(f"[{time.time()-t0:5.0f}s]", *x, flush=True)

# ---------- load ----------
rows, seen = [], set()
for fn in sorted(glob.glob("data/cite15_raw_*.jsonl.gz")):
    for l in gzip.open(fn, "rt"):
        w = json.loads(l)
        if w["id"] in seen or not w.get("abstract") or not w.get("publication_year"):
            continue
        seen.add(w["id"]); y0 = w["publication_year"]
        late = sum(c["cited_by_count"] for c in (w.get("counts_by_year") or []) if c["year"] > y0 + 15)
        w["c15"] = max(0, (w.get("cited_by_count") or 0) - late)
        rows.append(w)
rows.sort(key=lambda w: w["id"])
train = [w for w in rows if w["publication_year"] < TEST_YEAR]
test = [w for w in rows if w["publication_year"] == TEST_YEAR]
log("papers", len(rows), "train", len(train), "test", len(test))
Y = lambda ws: [math.log1p(w["c15"]) for w in ws]
ytr, yte = Y(train), Y(test)

# ---------- raw metadata ----------
def src(w): return ((w.get("primary_location") or {}).get("source") or {})
def cats(w):
    au = w.get("authorships") or []
    pt = w.get("primary_topic") or {}
    first = au[0] if au else {}
    inst = [i.get("id") for a in au for i in (a.get("institutions") or []) if i.get("id")]
    ctry = [c for a in au for c in (a.get("countries") or [])]
    return {
        "source": src(w).get("id") or "none", "source_type": src(w).get("type") or "none",
        "publisher": src(w).get("host_organization") or "none", "type": w.get("type") or "none",
        "topic": (pt.get("id") or "none"), "subfield": ((pt.get("subfield") or {}).get("id") or "none"),
        "field": ((pt.get("field") or {}).get("id") or "none"), "oa_status": ((w.get("open_access") or {}).get("oa_status") or "none"),
        "first_inst": ((first.get("institutions") or [{}])[0].get("id") if first.get("institutions") else "none") or "none",
        "first_country": ((first.get("countries") or ["none"])[0]),
        "lang": w.get("language") or "none",
        "_authors": [a.get("author", {}).get("id") for a in au if a.get("author", {}).get("id")],
        "_insts": sorted(set(inst)), "_ctry": sorted(set(ctry)),
    }
def nums(w):
    au = w.get("authorships") or []
    d = w.get("publication_date") or ""
    return {"n_auth": len(au), "n_inst": w.get("institutions_distinct_count") or 0, "n_ctry": w.get("countries_distinct_count") or 0,
            "log_refs": math.log1p(w.get("referenced_works_count") or 0), "abs_len": math.log1p(len(w["abstract"])),
            "title_len": len((w.get("title") or "").split()), "is_oa": 1.0 if (w.get("open_access") or {}).get("is_oa") else 0.0,
            "month": int(d[5:7]) if len(d) >= 7 else 0, "year_in_window": w["publication_year"] - 2008}
Ctr = [cats(w) for w in train]; Cte = [cats(w) for w in test]
CAT_KEYS = ["source", "source_type", "publisher", "type", "topic", "subfield", "field", "oa_status", "first_inst", "first_country", "lang"]
MULTI = ["_authors", "_insts", "_ctry"]

# ---------- out-of-fold target encoding ----------
K = 5
fold = [int(w["id"][-3:].lstrip("W") or 0) % K if w["id"][-3:].isdigit() else hash(w["id"]) % K for w in train]
gmean = sum(ytr) / len(ytr); M = 8.0
def te_stats(idx, key, multi=False):
    s = collections.defaultdict(float); n = collections.defaultdict(int)
    for i in idx:
        vals = Ctr[i][key] if multi else [Ctr[i][key]]
        for v in vals:
            s[v] += ytr[i]; n[v] += 1
    return s, n
def te_val(st, c, multi=False):
    s, n = st
    vals = c if multi else [c]
    enc = [((s.get(v, 0.0) + M * gmean) / (n.get(v, 0) + M), n.get(v, 0)) for v in vals]
    if not multi:
        return {"m": enc[0][0], "cnt": math.log1p(enc[0][1])}
    if not enc:
        return {"m": gmean, "mx": gmean, "cnt": 0.0, "known": 0.0}
    return {"m": sum(e for e, _ in enc) / len(enc), "mx": max(e for e, _ in enc),
            "cnt": math.log1p(sum(c for _, c in enc)), "known": sum(1 for _, c in enc if c > 0) / len(enc)}
def te_features():
    Ftr = [dict() for _ in train]; Fte = [dict() for _ in test]
    for key in CAT_KEYS + MULTI:
        multi = key in MULTI
        for k in range(K):
            st = te_stats([i for i in range(len(train)) if fold[i] != k], key, multi)
            for i in range(len(train)):
                if fold[i] == k:
                    for a, b in te_val(st, Ctr[i][key], multi).items():
                        Ftr[i][f"te_{key}_{a}"] = b
        st = te_stats(range(len(train)), key, multi)
        for i in range(len(test)):
            for a, b in te_val(st, Cte[i][key], multi).items():
                Fte[i][f"te_{key}_{a}"] = b
    return Ftr, Fte

# ---------- text: TF-IDF ridge (SGD), OOF ----------
def text_features():
    docs_tr = [tokens((w.get("title") or "") + ". " + w["abstract"]) for w in train]
    docs_te = [tokens((w.get("title") or "") + ". " + w["abstract"]) for w in test]
    df = collections.Counter(t for d in docs_tr for t in set(d))
    N = len(docs_tr)
    idf = {t: math.log(N / c) for t, c in df.items() if 3 <= c <= 0.3 * N}
    def vec(d):
        tf = collections.Counter(t for t in d if t in idf)
        v = {t: (1 + math.log(c)) * idf[t] for t, c in tf.items()}
        nr = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return [(t, x / nr) for t, x in v.items()]
    Vtr = [vec(d) for d in docs_tr]; Vte = [vec(d) for d in docs_te]
    log("text vocab", len(idf))
    def ridge(idx, epochs=6, lr0=0.5, l2=1e-6):
        w = collections.defaultdict(float); b = sum(ytr[i] for i in idx) / len(idx)
        order = list(idx); rng = random.Random(7)
        step = 0
        for ep in range(epochs):
            rng.shuffle(order)
            for i in order:
                step += 1; lr = lr0 / (1 + step / 50000)
                p = b + sum(w[t] * x for t, x in Vtr[i]); e = p - ytr[i]
                b -= lr * e * 0.01
                for t, x in Vtr[i]:
                    w[t] -= lr * (e * x + l2 * w[t])
        return w, b
    pr = lambda m, v: m[1] + sum(m[0].get(t, 0.0) * x for t, x in v)
    oof = [0.0] * N
    for k in range(K):
        m = ridge([i for i in range(N) if fold[i] != k])
        for i in range(N):
            if fold[i] == k:
                oof[i] = pr(m, Vtr[i])
        log("ridge fold", k)
    m = ridge(range(N))
    te = [pr(m, v) for v in Vte]
    top = sorted(m[0].items(), key=lambda t: -t[1])
    log("top+ terms", [t for t, _ in top[:25]]); log("top- terms", [t for t, _ in top[-15:]])
    return [{"text_ridge": v} for v in oof], [{"text_ridge": v} for v in te]

# ---------- assemble ----------
Ftr = [{} for _ in train]; Fte = [{} for _ in test]
if FEAT in ("all", "meta"):
    for i, w in enumerate(train): Ftr[i].update(nums(w))
    for i, w in enumerate(test): Fte[i].update(nums(w))
    a, b = te_features()
    for i in range(len(train)): Ftr[i].update(a[i])
    for i in range(len(test)): Fte[i].update(b[i])
    log("meta features done")
if FEAT in ("all", "text"):
    a, b = text_features()
    for i in range(len(train)): Ftr[i].update(a[i])
    for i in range(len(test)): Fte[i].update(b[i])
keys = sorted(Ftr[0])
Xtr = [[f.get(k, 0.0) for k in keys] for f in Ftr]; Xte = [[f.get(k, 0.0) for k in keys] for f in Fte]
log("features", len(keys))
model = GBDT(n_trees=int(A.get("--trees", 300)), depth=int(A.get("--depth", 5)), lr=float(A.get("--lr", 0.05)),
             min_leaf=int(A.get("--min_leaf", 50)), loss="l2", colsample=float(A.get("--colsample", 0.7)), n_bins=32).fit(Xtr, ytr, keys)
pred = [model.predict(x) for x in Xte]
log("model trained")

# ---------- metrics ----------
def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2
        i = j + 1
    return r
def pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a)); sb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb or 1)
def metrics(p, y, label):
    n = len(y); mae = sum(abs(a - b) for a, b in zip(p, y)) / n
    vy = sum((b - sum(y) / n) ** 2 for b in y) / n
    r2 = 1 - sum((a - b) ** 2 for a, b in zip(p, y)) / n / vy
    within2 = sum(1 for a, b in zip(p, y) if abs(math.expm1(a) - math.expm1(b)) <= max(2.0, 0.5 * math.expm1(b))) / n
    k = max(1, n // 10)
    top_true = set(sorted(range(n), key=lambda i: -y[i])[:k]); top_pred = set(sorted(range(n), key=lambda i: -p[i])[:k])
    k1 = max(1, n // 100)
    t1 = set(sorted(range(n), key=lambda i: -y[i])[:k1]); p1 = set(sorted(range(n), key=lambda i: -p[i])[:k1])
    return dict(set=label, n=n, spearman=round(pearson(rank(p), rank(y)), 4), pearson_log=round(pearson(p, y), 4),
                mae_log=round(mae, 4), r2_log=round(r2, 4), within_x=round(within2, 4),
                top10pct_overlap=round(len(top_true & top_pred) / k, 4), top1pct_overlap=round(len(t1 & p1) / k1, 4))
res = [metrics(pred, yte, "model")]
med = sorted(ytr)[len(ytr) // 2]
res.append(metrics([med] * len(yte), yte, "baseline_median"))
for fid, name in (("fields/17", "cs"), ("fields/26", "math")):
    idx = [i for i, c in enumerate(Cte) if c["field"].endswith(fid)]
    if idx: res.append(metrics([pred[i] for i in idx], [yte[i] for i in idx], f"model_{name}"))
for r in res: log(json.dumps(r))
imp = collections.Counter()
def walk(n):
    if n[0] == "S": imp[keys[n[1]]] += 1; walk(n[3]); walk(n[4])
for t in model.trees: walk(t)
log("split counts", imp.most_common(15))
os.makedirs("results/cite15", exist_ok=True)
json.dump({"tag": TAG, "args": A, "n_train": len(train), "n_test": len(test), "metrics": res, "keys": keys},
          open(f"results/cite15/{TAG}.json", "w"), indent=1)
json.dump(model.to_json(), open(f"results/cite15/{TAG}_model.json", "w"))
with gzip.open(f"results/cite15/{TAG}_pred.jsonl.gz", "wt") as f:
    for w, p, y in zip(test, pred, yte):
        f.write(json.dumps({"id": w["id"], "pred_c15": round(math.expm1(p), 3), "true_c15": w["c15"]}) + "\n")
log("done")
