"""15-year citation prediction (v2: numpy/sklearn/LightGBM).

Label: log1p(citations accumulated through publication_year+15), exact via counts_by_year.
Features (all available at publication time, no citation information about the paper itself):
  meta : authors/institutions/countries counts, reference count, OA, month, abstract/title length, type, language
  te   : out-of-fold target encodings of venue, publisher, topic, subfield, institutions, countries, authors
  tfidf: OOF ridge prediction on TF-IDF(1-2gram) + SVD-64
  spec : SPECTER2 embedding -> OOF ridge prediction + PCA-32 + kNN label mean (OOF)
Model: LightGBM (l2 on log1p).  Time split: train < test_year, test = test_year.
Usage: .venv/bin/python scripts/c15.py --test_year=2011 --feats=meta,te,tfidf,spec --tag=...
"""
import gzip, json, math, os, sys, time, glob, collections
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.decomposition import TruncatedSVD, PCA
from scipy.stats import spearmanr, pearsonr
import lightgbm as lgb

A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
TEST_YEAR = int(A.get("--test_year", 2011)); FEATS = set(A.get("--feats", "meta,te,tfidf").split(","))
TAG = A.get("--tag", f"c15_{'-'.join(sorted(FEATS))}_{TEST_YEAR}")
MIN_YEAR = int(A.get("--min_year", 2008))
t0 = time.time()
def log(*x): print(f"[{time.time()-t0:5.0f}s]", *x, flush=True)

rows, seen = [], set()
for fn in sorted(glob.glob("data/cite15_raw_*.jsonl.gz")) + sorted(glob.glob("data/cite15_old_*.jsonl.gz")):
    try:
        for l in gzip.open(fn, "rt"):
            w = json.loads(l)
            if w["id"] in seen or not w.get("abstract") or not w.get("publication_year"):
                continue
            seen.add(w["id"]); y0 = w["publication_year"]
            late = sum(c["cited_by_count"] for c in (w.get("counts_by_year") or []) if c["year"] > y0 + 15)
            w["c15"] = max(0, (w.get("cited_by_count") or 0) - late)
            rows.append(w)
    except EOFError:
        pass
rows.sort(key=lambda w: w["id"])
rows = [w for w in rows if MIN_YEAR <= w["publication_year"] <= TEST_YEAR]
tr = np.array([w["publication_year"] < TEST_YEAR for w in rows]); te = ~tr
if "--train_frac" in A:
    keep = np.random.RandomState(5).rand(len(rows)) < float(A["--train_frac"])
    sel = te | (tr & keep); rows = [w for w, s_ in zip(rows, sel) if s_]
    tr = np.array([w["publication_year"] < TEST_YEAR for w in rows]); te = ~tr
y = np.log1p(np.array([w["c15"] for w in rows], dtype=float))
log("papers", len(rows), "train", tr.sum(), "test", te.sum())
K = 5
rng = np.random.RandomState(0)
fold = rng.randint(0, K, len(rows)); fold[te] = -1
tri = np.where(tr)[0]

def src(w): return ((w.get("primary_location") or {}).get("source") or {})
def cats(w):
    au = w.get("authorships") or []; pt = w.get("primary_topic") or {}
    first = au[0] if au else {}
    return {"source": src(w).get("id") or "none", "source_type": src(w).get("type") or "none",
            "publisher": src(w).get("host_organization") or "none", "type": w.get("type") or "none",
            "topic": pt.get("id") or "none", "subfield": (pt.get("subfield") or {}).get("id") or "none",
            "field": (pt.get("field") or {}).get("id") or "none",
            "oa_status": (w.get("open_access") or {}).get("oa_status") or "none",
            "first_inst": (first.get("institutions") or [{}])[0].get("id") if first.get("institutions") else "none",
            "first_country": (first.get("countries") or ["none"])[0], "lang": w.get("language") or "none",
            "_authors": [a.get("author", {}).get("id") for a in au if a.get("author", {}).get("id")],
            "_insts": sorted({i.get("id") for a in au for i in (a.get("institutions") or []) if i.get("id")}),
            "_ctry": sorted({c for a in au for c in (a.get("countries") or [])})}
CAT = [cats(w) for w in rows]
PREPRINT = A.get("--scenario") == "preprint"
if PREPRINT:  # submission-time scenario: no venue/publisher/OA/licence/DOI information
    for c in CAT:
        for k in ("source", "source_type", "publisher", "oa_status", "type"): c[k] = "none"
    for w in rows:
        w["primary_location"] = {}; w["open_access"] = {}; w["type"] = "article"
cols, names = [], []
def add(mat, nm):
    mat = np.asarray(mat, dtype=float)
    if mat.ndim == 1: mat = mat[:, None]
    cols.append(mat); names.extend(nm if isinstance(nm, list) else [f"{nm}_{i}" for i in range(mat.shape[1])] if mat.shape[1] > 1 else [nm])

if "meta" in FEATS:
    def nums(w):
        au = w.get("authorships") or []; d = w.get("publication_date") or ""
        return [len(au), w.get("institutions_distinct_count") or 0, w.get("countries_distinct_count") or 0,
                math.log1p(w.get("referenced_works_count") or 0), math.log1p(len(w["abstract"])), len((w.get("title") or "").split()),
                1.0 if (w.get("open_access") or {}).get("is_oa") else 0.0, int(d[5:7]) if len(d) >= 7 else 0,
                1.0 if src(w).get("id") else 0.0, 1.0 if (w.get("language") or "en") == "en" else 0.0]
    add([nums(w) for w in rows], ["n_auth", "n_inst", "n_ctry", "log_refs", "abs_len", "title_len", "is_oa", "month", "has_source", "is_en"])
    for key in ("source_type", "type", "oa_status", "field"):
        vocab = {v: i for i, v in enumerate(sorted({c[key] for c in CAT}))}
        add([vocab[c[key]] for c in CAT], f"cat_{key}")

if "meta2" in FEATS:
    def m2(w):
        pl = w.get("primary_location") or {}; so = pl.get("source") or {}
        au = w.get("authorships") or []
        return [1.0 if so.get("is_core") else 0.0, 1.0 if so.get("is_in_doaj") else 0.0, 1.0 if so.get("issn_l") else 0.0,
                1.0 if pl.get("license") else 0.0, 1.0 if pl.get("pdf_url") else 0.0, 1.0 if (pl.get("doi") or "").startswith("http") else 0.0,
                1.0 if (pl.get("version") or "") == "publishedVersion" else 0.0,
                sum(1 for a in au if a.get("institutions")) / (len(au) or 1),
                1.0 if any(i.get("type") == "company" for a in au for i in (a.get("institutions") or [])) else 0.0,
                len({i.get("country_code") for a in au for i in (a.get("institutions") or [])}),
                float((w.get("primary_topic") or {}).get("score") or 0.0)]
    add([m2(w) for w in rows], ["is_core", "in_doaj", "has_issn", "has_license", "has_pdf", "has_doi", "published_version",
                                "affil_frac", "has_company", "n_inst_ctry", "topic_score"])

if "te" in FEATS:
    gm = y[tr].mean(); M = 8.0
    for key in ("source", "publisher", "topic", "subfield", "first_inst", "first_country", "_authors", "_insts", "_ctry"):
        multi = key.startswith("_")
        out = np.zeros((len(rows), 4 if multi else 2))
        def stats(idx):
            s = collections.defaultdict(float); n = collections.defaultdict(int)
            for i in idx:
                for v in (CAT[i][key] if multi else [CAT[i][key]]):
                    s[v] += y[i]; n[v] += 1
            return s, n
        def enc(st, i):
            s, n = st; vals = CAT[i][key] if multi else [CAT[i][key]]
            e = [((s.get(v, 0.0) + M * gm) / (n.get(v, 0) + M), n.get(v, 0)) for v in vals]
            if not multi: return [e[0][0], math.log1p(e[0][1])]
            if not e: return [gm, gm, 0.0, 0.0]
            return [sum(a for a, _ in e) / len(e), max(a for a, _ in e), math.log1p(sum(c for _, c in e)), sum(1 for _, c in e if c) / len(e)]
        for k in range(K):
            st = stats(np.where(fold == k + 0 if False else (tr & (fold != k)))[0])
            for i in np.where(fold == k)[0]: out[i] = enc(st, i)
        st = stats(tri)
        for i in np.where(te)[0]: out[i] = enc(st, i)
        add(out, [f"te{key}_{s}" for s in (["m", "mx", "cnt", "known"] if multi else ["m", "cnt"])])
    log("te done")

def oof_ridge(X, alpha):
    p = np.zeros(len(rows))
    for k in range(K):
        m = Ridge(alpha=alpha).fit(X[tr & (fold != k)], y[tr & (fold != k)])
        p[fold == k] = m.predict(X[fold == k])
    m = Ridge(alpha=alpha).fit(X[tr], y[tr]); p[te] = m.predict(X[te])
    return p

def oof_logit(X, yb, C):
    from sklearn.linear_model import LogisticRegression
    p = np.zeros(len(rows))
    for k in range(K):
        m = LogisticRegression(C=C, max_iter=300, solver="liblinear").fit(X[tr & (fold != k)], yb[tr & (fold != k)])
        p[fold == k] = m.decision_function(X[fold == k])
    m = LogisticRegression(C=C, max_iter=300, solver="liblinear").fit(X[tr], yb[tr]); p[te] = m.decision_function(X[te])
    return p
CNT = np.expm1(y)
TAIL_T = [("zero", CNT < 0.5), ("ge20", CNT >= 20), ("ge100", CNT >= 100)]
texts = [(w.get("title") or "") + ". " + w["abstract"] for w in rows]
if "tfidf" in FEATS:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.3, sublinear_tf=True, max_features=300000, stop_words="english")
    vec.fit([texts[i] for i in tri]); X = vec.transform(texts)
    add(oof_ridge(X, float(A.get("--alpha", 3.0))), "tfidf_ridge")
    svd = TruncatedSVD(64, random_state=0).fit(X[tr]); add(svd.transform(X), "svd")
    log("tfidf done", X.shape)
    if "tail" in FEATS:
        for nm_, yb in TAIL_T:
            add(oof_logit(X, yb.astype(int), 1.0), f"tail_tfidf_{nm_}")
        log("tail tfidf done")
    del vec
    if "tknn" in FEATS:
        Xtr_ = X[tri].T.tocsr(); ytr_ = y[tri]; ftr_ = fold[tri]
        kn = np.zeros((len(rows), 3))
        for s0 in range(0, len(rows), 1000):
            S = (X[s0:s0 + 1000] @ Xtr_).toarray()
            for j in range(S.shape[0]):
                if fold[s0 + j] >= 0: S[j, ftr_ == fold[s0 + j]] = -1
            idx = np.argpartition(-S, 20, axis=1)[:, :20]
            sims = np.take_along_axis(S, idx, 1); labs = ytr_[idx]; wts = np.maximum(sims, 0) ** 2 + 1e-9
            kn[s0:s0 + 1000] = np.c_[(labs * wts).sum(1) / wts.sum(1), labs.mean(1), sims.max(1)]
        add(kn, ["tknn_wmean", "tknn_mean", "tknn_maxsim"])
        del Xtr_, S
        log("tknn done")
    if "lin" in FEATS:
        from sklearn.feature_extraction import FeatureHasher
        import scipy.sparse as sp
        def toks(c):
            t = [f"{k}={c[k]}" for k in ("source", "publisher", "topic", "subfield", "first_inst", "first_country", "type", "source_type", "lang")]
            t += [f"au={a}" for a in c["_authors"]] + [f"in={a}" for a in c["_insts"]] + [f"co={a}" for a in c["_ctry"]]
            return t
        H = FeatureHasher(2 ** 20, input_type="string", alternate_sign=False).transform(toks(c) for c in CAT)
        nm = np.array([[math.log1p(w.get("referenced_works_count") or 0), len(w.get("authorships") or []) ** 0.5] for w in rows])
        XL = sp.hstack([X, H * 0.5, sp.csr_matrix(nm)]).tocsr()
        add(oof_ridge(XL, float(A.get("--alpha_lin", 2.0))), "lin_all")
        log("lin done")

if "spec" in FEATS:
    emb = np.load("data/specter2_emb.npy", mmap_mode="r"); eids = json.load(open("data/specter2_ids.json"))
    pos = {e: i for i, e in enumerate(eids)}
    keep = np.array([w["id"] in pos for w in rows])
    log("specter coverage", keep.mean())
    E = np.zeros((len(rows), emb.shape[1]), dtype=np.float32)
    ix = np.array([pos.get(w["id"], -1) for w in rows]); ok = ix >= 0
    E[ok] = emb[np.sort(ix[ok])][np.argsort(np.argsort(ix[ok]))]
    E /= (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    add(oof_ridge(E, 1.0), "spec_ridge")
    if "tail" in FEATS:
        for nm_, yb in TAIL_T:
            add(oof_logit(E, yb.astype(int), 1.0), f"tail_spec_{nm_}")
        log("tail spec done")
    pca = PCA(32, random_state=0).fit(E[tr]); add(pca.transform(E), "spec_pca")
    # kNN label mean (cosine), OOF for train rows
    knn = np.zeros((len(rows), 6))
    Etr = E[tri]; ytr_ = y[tri]; ftr = fold[tri]
    import gc; gc.collect(); B = 512
    for s in range(0, len(rows), B):
        S = E[s:s + B] @ Etr.T
        for j in range(S.shape[0]):
            i = s + j
            if fold[i] >= 0: S[j, ftr == fold[i]] = -2
        idx = np.argpartition(-S, 20, axis=1)[:, :20]
        sims = np.take_along_axis(S, idx, 1); labs = ytr_[idx]
        wts = np.maximum(sims, 0) ** 4 + 1e-9
        knn[s:s + B, 0] = (labs * wts).sum(1) / wts.sum(1)
        knn[s:s + B, 1] = labs.mean(1)
        knn[s:s + B, 2] = sims.max(1)
        knn[s:s + B, 3] = np.percentile(labs, 90, axis=1); knn[s:s + B, 4] = labs.max(1); knn[s:s + B, 5] = (labs == 0).mean(1)
    add(knn, ["knn_wmean", "knn_mean", "knn_maxsim", "knn_p90", "knn_max", "knn_zero"])
    log("specter done")

X = np.hstack(cols); log("features", X.shape)
if "--dump" in A:
    np.savez(A["--dump"], X=X.astype(np.float32), y=y, names=np.array(names), tr=tr, te=te,
             c15=np.array([w["c15"] for w in rows]), year=np.array([w["publication_year"] for w in rows]),
             field=np.array([c["field"] for c in CAT]), ids=np.array([w["id"] for w in rows]))
    log("dumped", A["--dump"]); sys.exit(0)
if "--grid" in A:
    yrs_ = np.array([w["publication_year"] for w in rows]); vy_ = yrs_[tr].max()
    fi, vi = tr & (yrs_ < vy_), tr & (yrs_ == vy_)
    for spec in A["--grid"].split(";"):
        pp = dict(objective="regression", learning_rate=0.03, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, num_threads=int(A.get("--threads", 1)))
        for kv in spec.split(","):
            k, v = kv.split(":"); pp[k] = type(pp.get(k, 0.0))(v) if k in pp else float(v)
        d1 = lgb.Dataset(X[fi], y[fi], feature_name=names); d2 = lgb.Dataset(X[vi], y[vi], reference=d1)
        bb = lgb.train(pp, d1, 5000, valid_sets=[d2], callbacks=[lgb.early_stopping(200, verbose=False)])
        mm = lgb.train(pp, lgb.Dataset(X[tr], y[tr], feature_name=names), int(bb.best_iteration * 1.1))
        pt = mm.predict(X[te])
        log("GRID", spec, "iters", bb.best_iteration, "val_l2", round(bb.best_score["valid_0"]["l2"], 4),
            "test_spearman", round(float(spearmanr(pt, y[te])[0]), 4), "test_r2", round(float(1 - ((pt - y[te]) ** 2).mean() / y[te].var()), 4))
    sys.exit(0)
params = dict(objective="regression", learning_rate=float(A.get("--lr", 0.03)), num_leaves=int(A.get("--leaves", 63)),
              min_data_in_leaf=int(A.get("--min_leaf", 40)), feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, verbose=-1, seed=0, num_threads=int(A.get("--threads", 1)))
# early stopping on a time-consistent internal validation: last training year
vy = max(w["publication_year"] for w, t in zip(rows, tr) if t)
yrs = np.array([w["publication_year"] for w in rows])
fit_i = tr & (yrs < vy); val_i = tr & (yrs == vy)
d1 = lgb.Dataset(X[fit_i], y[fit_i], feature_name=names); d2 = lgb.Dataset(X[val_i], y[val_i], reference=d1)
b = lgb.train(params, d1, 5000, valid_sets=[d2], callbacks=[lgb.early_stopping(200, verbose=False)])
nbest = b.best_iteration; log("best iters", nbest)
model = lgb.train(params, lgb.Dataset(X[tr], y[tr], feature_name=names), int(nbest * 1.1))
pred = model.predict(X)

def metrics(p, t, label):
    k = max(1, len(t) // 10); k1 = max(1, len(t) // 100)
    tt = set(np.argsort(-t)[:k]); pp = set(np.argsort(-p)[:k]); t1 = set(np.argsort(-t)[:k1]); p1 = set(np.argsort(-p)[:k1])
    ct, cp = np.expm1(t), np.expm1(np.maximum(p, 0))
    return dict(set=label, n=int(len(t)), spearman=round(float(spearmanr(p, t)[0]), 4), pearson_log=round(float(pearsonr(p, t)[0]), 4),
                mae_log=round(float(np.abs(p - t).mean()), 4), r2_log=round(float(1 - ((p - t) ** 2).mean() / t.var()), 4),
                within=round(float((np.abs(cp - ct) <= np.maximum(2, 0.5 * ct)).mean()), 4),
                top10pct=round(len(tt & pp) / k, 4), top1pct=round(len(t1 & p1) / k1, 4))
res = [metrics(pred[te], y[te], "model"), metrics(np.full(te.sum(), np.median(y[tr])), y[te], "median_baseline")]
fld = np.array([c["field"] for c in CAT])
for f, nm in (("fields/17", "cs"), ("fields/26", "math")):
    m = te & np.char.endswith(fld.astype(str), f)
    if m.sum(): res.append(metrics(pred[m], y[m], f"model_{nm}"))
for r in res: log(json.dumps(r))
imp = sorted(zip(model.feature_importance("gain"), names), reverse=True)[:20]
log("top gain", [(n, round(g / 1e3)) for g, n in imp])
os.makedirs("results/cite15", exist_ok=True)
json.dump({"tag": TAG, "args": A, "metrics": res, "n_features": X.shape[1], "best_iter": nbest}, open(f"results/cite15/{TAG}.json", "w"), indent=1)
model.save_model(f"results/cite15/{TAG}.lgb")
log("done")
