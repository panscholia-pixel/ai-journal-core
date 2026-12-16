"""R1 features from merged references (content-eligible, prefix bc_). Appends them to a feature dump.
Usage: .venv/bin/python scripts/c15_refs_feats.py --dump=data/feat/full_2011.npz --out=data/feat/fullR1_2011.npz
Labels: training papers only, out-of-fold for training rows. Label-free features use only citing papers published before the target's year."""
import sys, json, gzip, glob, re, time
import numpy as np, scipy.sparse as sp
A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a); t0 = time.time()
log = lambda *x: print(f"[{time.time()-t0:.0f}s]", *x, flush=True)
D = dict(np.load(A["--dump"])); n = len(D["ids"]); tr, te, y, yr = D["tr"], D["te"], D["y"], D["year"]
num = np.array([int(i.rsplit("/W", 1)[1]) for i in D["ids"]]); M_ = np.load(A.get("--refs", "data/refs_merged.npz"))
row = np.searchsorted(M_["ids"], num); assert (M_["ids"][row] == num).all()
ptr, ref, U = M_["ptr"], np.searchsorted(M_["U"], M_["ref"]), M_["U"]; ln = np.diff(ptr)[row]
ci = np.concatenate([ref[ptr[r]:ptr[r + 1]] for r in row]); ri = np.repeat(np.arange(n), ln); has = ln > 0
M = sp.csr_matrix((np.ones(len(ci), np.float32), (ri, ci)), shape=(n, len(U))); log("coverage train/test", has[tr].mean(), has[te].mean(), "nnz", M.nnz)
title = {}
for fn in glob.glob("data/cite15_raw_*.jsonl.gz"):
    for l in gzip.open(fn, "rt"): r = json.loads(l); title[r["id"]] = re.sub(r"\W+", "", (r.get("title") or "").lower())
_, tid = np.unique([title[i] or i for i in D["ids"]], return_inverse=True)
fold = np.random.RandomState(0).randint(0, 5, n); fold[te] = -1
df = np.asarray(M.sum(0)).ravel(); W = M @ sp.diags(np.log((n + 1) / (df + 1)).astype(np.float32))
W = (sp.diags(1 / (np.sqrt(np.asarray(W.multiply(W).sum(1)).ravel()) + 1e-9)) @ W).tocsr()
tri = np.where(tr & has)[0]; Wt = W[tri].T.tocsr(); yt, ft, tt = y[tri], fold[tri], tid[tri]; gm = y[tr].mean(); K = 20; F = np.full((n, 6), np.nan)
for s in range(0, n, 1000):
    S = (W[s:s + 1000] @ Wt).tocsr()
    for j in range(S.shape[0]):
        i = s + j
        if not has[i]: continue
        a = slice(S.indptr[j], S.indptr[j + 1]); c, v = S.indices[a], S.data[a]; k = (tt[c] != tid[i]) & (ft[c] != fold[i]) & (v > 0); c, v = c[k], v[k]
        F[i, 5] = len(c)
        if not len(c): F[i, 2] = 0; continue
        if len(c) > K: q = np.argpartition(-v, K)[:K]; c, v = c[q], v[q]
        l = yt[c]; F[i, :5] = ((l * v * v).sum() / (v * v).sum(), (l * v).sum() / v.sum(), v.max(), np.percentile(l, 90), ((l * v).sum() + gm) / (v.sum() + 1))
    if s % 30000 == 0: log("knn", s)
# mean label of training papers citing the same reference (out-of-fold, same-title records excluded)
T = np.full((n, 4), np.nan); m = 5.0
dup = {}
for i in np.where(tr & has)[0]: dup.setdefault(tid[i], []).append(i)
for k in range(-1, 5):
    msk = tr & has & (fold != k); B = np.asarray(M[msk].T @ np.c_[y[msk], np.ones(msk.sum())])
    for i in np.where((fold == k) & has)[0]:
        c = ci[M.indptr[i]:M.indptr[i + 1]] if False else M.indices[M.indptr[i]:M.indptr[i + 1]]; b = B[c].copy()
        for d in dup.get(tid[i], ()):
            if msk[d] and d != i: b -= np.isin(c, M.indices[M.indptr[d]:M.indptr[d + 1]])[:, None] * np.array([y[d], 1.0])
        e = (b[:, 0] + m * gm) / (b[:, 1] + m); kn = b[:, 1] > 0.5
        T[i] = (e[kn].mean() if kn.any() else gm, e.max(), kn.mean(), np.log1p(b[:, 1]).mean())
log("reference label encoding done")
# label-free, time-safe reference impact and age
C = np.cumsum(M_["cites"], 1); uy = M_["uyear"]; N = np.full((n, 13), np.nan)
for i in np.where(has)[0]:
    c = M.indices[M.indptr[i]:M.indptr[i + 1]]; Y = int(yr[i]); e = int(np.clip(Y - 1 - 1999, 0, 12)); p = C[c, e].astype(float); r3 = p - C[c, max(e - 3, 0)]; lp = np.log1p(p)
    g = uy[c]; g = Y - g[(g > 1600) & (g <= Y)]
    N[i] = (np.log1p(len(c)), lp.mean(), np.median(lp), lp.max(), np.percentile(lp, 90), (p == 0).mean(), np.log1p(r3).mean(), np.log1p(r3).max(), (r3.sum() + 1) / (p.sum() + 5),
            *((g.mean(), np.median(g), (g <= 3).mean(), g.min()) if len(g) else (np.nan,) * 4))
names = ["bc_wmean", "bc_mean", "bc_maxsim", "bc_p90", "bc_shrunk", "bc_nnb", "bc_rte_mean", "bc_rte_max", "bc_rte_known", "bc_rte_logn", "bc_log_n", "bc_pop_mean", "bc_pop_med", "bc_pop_max", "bc_pop_p90",
         "bc_pop_zero", "bc_rec_mean", "bc_rec_max", "bc_rec_share", "bc_age_mean", "bc_age_med", "bc_age_le3", "bc_age_min"]
X = np.c_[F, T, N].astype(np.float32); D["X"] = np.c_[D["X"], X]; D["names"] = np.r_[D["names"], names]
from scipy.stats import spearmanr
for j, nm in enumerate(names):
    k = te & np.isfinite(X[:, j]); log(f"{nm:13s} n {k.sum()} test Spearman {spearmanr(X[k, j], y[k])[0]:+.3f}")
D["bc_has"] = has; np.savez(A["--out"], **D); log("saved", A["--out"])
