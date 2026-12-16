"""15-year citation predictor: reusable fit / predict pipeline.

fit(rows)      : rows = OpenAlex-like work dicts with 'c15' label (see scripts/c15.py for label definition)
predict(rows)  : same dict format without label (title, abstract, authorships, primary_location, ...)
Returns predicted 15-year citations (median-type point estimate) and an 80% interval (quantile models).
"""
import math, collections, json, pickle
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.decomposition import TruncatedSVD, PCA
import lightgbm as lgb

K = 5
TE_KEYS = ("source", "publisher", "topic", "subfield", "first_inst", "first_country", "_authors", "_insts", "_ctry")


def _src(w): return ((w.get("primary_location") or {}).get("source") or {})


def cats(w):
    au = w.get("authorships") or []; pt = w.get("primary_topic") or {}
    first = au[0] if au else {}
    return {"source": _src(w).get("id") or "none", "source_type": _src(w).get("type") or "none",
            "publisher": _src(w).get("host_organization") or "none", "type": w.get("type") or "none",
            "topic": pt.get("id") or "none", "subfield": (pt.get("subfield") or {}).get("id") or "none",
            "field": (pt.get("field") or {}).get("id") or "none",
            "oa_status": (w.get("open_access") or {}).get("oa_status") or "none",
            "first_inst": (first.get("institutions") or [{}])[0].get("id") if first.get("institutions") else "none",
            "first_country": (first.get("countries") or ["none"])[0], "lang": w.get("language") or "none",
            "_authors": [a.get("author", {}).get("id") for a in au if a.get("author", {}).get("id")],
            "_insts": sorted({i.get("id") for a in au for i in (a.get("institutions") or []) if i.get("id")}),
            "_ctry": sorted({c for a in au for c in (a.get("countries") or [])})}


def meta(w):
    au = w.get("authorships") or []; d = w.get("publication_date") or ""
    pl = w.get("primary_location") or {}; so = pl.get("source") or {}
    return [len(au), w.get("institutions_distinct_count") or 0, w.get("countries_distinct_count") or 0,
            math.log1p(w.get("referenced_works_count") or 0), math.log1p(len(w.get("abstract") or "")), len((w.get("title") or "").split()),
            1.0 if (w.get("open_access") or {}).get("is_oa") else 0.0, int(d[5:7]) if len(d) >= 7 else 0,
            1.0 if so.get("id") else 0.0, 1.0 if (w.get("language") or "en") == "en" else 0.0,
            1.0 if so.get("is_core") else 0.0, 1.0 if so.get("is_in_doaj") else 0.0, 1.0 if so.get("issn_l") else 0.0,
            1.0 if pl.get("license") else 0.0, 1.0 if pl.get("pdf_url") else 0.0, 1.0 if (pl.get("doi") or "").startswith("http") else 0.0,
            1.0 if (pl.get("version") or "") == "publishedVersion" else 0.0,
            sum(1 for a in au if a.get("institutions")) / (len(au) or 1),
            1.0 if any(i.get("type") == "company" for a in au for i in (a.get("institutions") or [])) else 0.0,
            len({i.get("country_code") for a in au for i in (a.get("institutions") or [])}),
            float((w.get("primary_topic") or {}).get("score") or 0.0)]


META_NAMES = ["n_auth", "n_inst", "n_ctry", "log_refs", "abs_len", "title_len", "is_oa", "month", "has_source", "is_en",
              "is_core", "in_doaj", "has_issn", "has_license", "has_pdf", "has_doi", "published_version", "affil_frac",
              "has_company", "n_inst_ctry", "topic_score"]
CAT_CODE_KEYS = ("source_type", "type", "oa_status", "field")


def text_of(w): return (w.get("title") or "") + ". " + (w.get("abstract") or "")


class C15Predictor:
    def __init__(self, use_spec=False, seed=0):
        self.use_spec, self.seed = use_spec, seed

    # ---------------- target encoding ----------------
    @staticmethod
    def _te_stats(C, y, idx, key):
        s = collections.defaultdict(float); n = collections.defaultdict(int)
        multi = key.startswith("_")
        for i in idx:
            for v in (C[i][key] if multi else [C[i][key]]):
                s[v] += y[i]; n[v] += 1
        return dict(s), dict(n)

    def _te_enc(self, st, c, key):
        s, n = st; gm, M = self.gm, 8.0; multi = key.startswith("_")
        vals = c[key] if multi else [c[key]]
        e = [((s.get(v, 0.0) + M * gm) / (n.get(v, 0) + M), n.get(v, 0)) for v in vals]
        if not multi: return [e[0][0], math.log1p(e[0][1])]
        if not e: return [gm, gm, 0.0, 0.0]
        return [sum(a for a, _ in e) / len(e), max(a for a, _ in e), math.log1p(sum(c_ for _, c_ in e)), sum(1 for _, c_ in e if c_) / len(e)]

    def _knn(self, Q, R, yR, exclude_fold=None, fq=None, fr=None, power=2, dense=False):
        out = np.zeros((Q.shape[0], 3))
        for s0 in range(0, Q.shape[0], 400):
            S = Q[s0:s0 + 400] @ R
            S = np.asarray(S.toarray() if sp.issparse(S) else S, dtype=np.float32)
            if exclude_fold:
                for j in range(S.shape[0]):
                    S[j, fr == fq[s0 + j]] = -2
            idx = np.argpartition(-S, 20, axis=1)[:, :20]
            sims = np.take_along_axis(S, idx, 1); labs = yR[idx]; wts = np.maximum(sims, 0) ** power + 1e-9
            out[s0:s0 + 400] = np.c_[(labs * wts).sum(1) / wts.sum(1), labs.mean(1), sims.max(1)]
        return out

    # ---------------- fit ----------------
    def fit(self, rows, emb=None, log=print):
        y = np.log1p(np.array([w["c15"] for w in rows], dtype=float)); n = len(rows)
        self.gm = y.mean()
        fold = np.random.RandomState(self.seed).randint(0, K, n)
        C = [cats(w) for w in rows]
        self.cat_vocab = {k: {v: i for i, v in enumerate(sorted({c[k] for c in C}))} for k in CAT_CODE_KEYS}
        cols = [np.array([meta(w) for w in rows]), np.array([[self.cat_vocab[k].get(c[k], -1) for k in CAT_CODE_KEYS] for c in C])]
        # TE: OOF for training rows; full stats stored for inference
        self.te = {}
        for key in TE_KEYS:
            width = 4 if key.startswith("_") else 2
            out = np.zeros((n, width))
            for k in range(K):
                st = self._te_stats(C, y, np.where(fold != k)[0], key)
                for i in np.where(fold == k)[0]: out[i] = self._te_enc(st, C[i], key)
            self.te[key] = self._te_stats(C, y, range(n), key)
            cols.append(out)
        log("te done")
        texts = [text_of(w) for w in rows]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.3, sublinear_tf=True, max_features=300000, stop_words="english").fit(texts)
        X = self.vec.transform(texts)
        oof = np.zeros(n)
        for k in range(K):
            m = Ridge(alpha=3.0).fit(X[fold != k], y[fold != k]); oof[fold == k] = m.predict(X[fold == k])
        self.ridge = Ridge(alpha=3.0).fit(X, y); cols.append(oof[:, None])
        self.svd = TruncatedSVD(64, random_state=0).fit(X); cols.append(self.svd.transform(X))
        self.Xtr_T = X.T.tocsr(); self.ytr = y
        cols.append(self._knn(X, self.Xtr_T, y, True, fold, fold))
        log("text done")
        if self.use_spec:
            E = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
            oof = np.zeros(n)
            for k in range(K):
                m = Ridge(alpha=1.0).fit(E[fold != k], y[fold != k]); oof[fold == k] = m.predict(E[fold == k])
            self.sridge = Ridge(alpha=1.0).fit(E, y); cols.append(oof[:, None])
            self.pca = PCA(32, random_state=0).fit(E); cols.append(self.pca.transform(E))
            self.Etr_T = np.ascontiguousarray(E.T.astype(np.float32))
            cols.append(self._knn(E.astype(np.float32), self.Etr_T, y, True, fold, fold, power=4))
            log("spec done")
        F = np.hstack(cols)
        params = dict(objective="regression", learning_rate=0.03, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=self.seed, num_threads=2)
        self.n_iter = getattr(self, "n_iter", 600)
        self.model = lgb.train(params, lgb.Dataset(F, y), self.n_iter)
        self.q = {}
        for a in (0.1, 0.9):
            pq = dict(params, objective="quantile", alpha=a)
            self.q[a] = lgb.train(pq, lgb.Dataset(F, y), self.n_iter)
        log("models done")
        return self

    # ---------------- predict ----------------
    def features(self, rows, emb=None):
        C = [cats(w) for w in rows]
        cols = [np.array([meta(w) for w in rows]), np.array([[self.cat_vocab[k].get(c[k], -1) for k in CAT_CODE_KEYS] for c in C])]
        for key in TE_KEYS:
            cols.append(np.array([self._te_enc(self.te[key], c, key) for c in C]))
        X = self.vec.transform([text_of(w) for w in rows])
        cols += [self.ridge.predict(X)[:, None], self.svd.transform(X), self._knn(X, self.Xtr_T, self.ytr)]
        if self.use_spec:
            E = (emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
            cols += [self.sridge.predict(E)[:, None], self.pca.transform(E), self._knn(E, self.Etr_T, self.ytr, power=4)]
        return np.hstack(cols)

    def predict(self, rows, emb=None):
        F = self.features(rows, emb)
        p = self.model.predict(F); lo = self.q[0.1].predict(F); hi = self.q[0.9].predict(F)
        return [{"pred_citations_15y": round(float(np.expm1(max(a, 0))), 3),
                 "interval80": [round(float(np.expm1(max(min(b, a), 0))), 3), round(float(np.expm1(max(c, a))), 3)]}
                for a, b, c in zip(p, lo, hi)]
