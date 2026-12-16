"""Bibliographic-coupling features for the 15-year citation model (content track: what the paper cites).

Aligned to a feature dump's row order. Out-of-fold for training rows (same folds as c15.py: RandomState(0).randint(0,5,n),
test rows use all training rows). Only training papers' labels are used. References are known at publication time.
Features:
  bc_wmean/bc_mean/bc_maxsim/bc_p90/bc_nnb : kNN (cosine on idf-weighted reference sets, 20 nearest training papers) label stats
  bc_rte_mean/max/known                    : reference-level target encoding = mean label of training papers citing the same reference
  bc_nrefs_found, bc_has                   : coverage
Usage: .venv/bin/python scripts/c15_bc.py --dump=data/feat/full_2011.npz --out=data/feat/bc_2011.npz
"""
import sys, gzip, json, time
import numpy as np, scipy.sparse as sp

A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
t0 = time.time()
def log(*x): print(f"[{time.time()-t0:5.0f}s]", *x, flush=True)
D = np.load(A["--dump"]); ids = D["ids"]; tr = D["tr"]; te = D["te"]; y = D["y"]; n = len(ids)
fold = np.random.RandomState(0).randint(0, 5, n); fold[te] = -1
pos = {e: i for i, e in enumerate(ids)}
refs = [None] * n
try:
    for l in gzip.open("data/refs.jsonl.gz", "rt"):
        w = json.loads(l); i = pos.get(w["id"])
        if i is not None: refs[i] = w["refs"]
except EOFError:
    pass
has = np.array([r is not None for r in refs]); log("coverage", has.mean(), "train", has[tr].mean(), "test", has[te].mean())
voc = {}; ri, ci = [], []
for i, r in enumerate(refs):
    for x in (r or []):
        ri.append(i); ci.append(voc.setdefault(x, len(voc)))
M = sp.csr_matrix((np.ones(len(ri), np.float32), (ri, ci)), shape=(n, len(voc)))
M.data[:] = 1.0
df = np.asarray(M.sum(0)).ravel(); idf = np.log((n + 1) / (df + 1)).astype(np.float32)
W = M @ sp.diags(idf); nr = np.sqrt(np.asarray(W.multiply(W).sum(1)).ravel()) + 1e-9
W = sp.diags(1 / nr) @ W; W = W.tocsr()
log("refs vocab", len(voc), "nnz", M.nnz)
tri = np.where(tr & has)[0]; Wt = W[tri].T.tocsr(); yt = y[tri]; ft = fold[tri]
F = np.full((n, 5), np.nan)
K = 20
for s in range(0, n, 2000):
    S = (W[s:s + 2000] @ Wt).toarray()
    for j in range(S.shape[0]):
        if fold[s + j] >= 0: S[j, ft == fold[s + j]] = 0
    idx = np.argpartition(-S, K, axis=1)[:, :K]; sims = np.take_along_axis(S, idx, 1); labs = yt[idx]
    w_ = sims ** 2; ok = w_.sum(1) > 0
    blk = np.c_[np.where(ok, (labs * w_).sum(1) / np.maximum(w_.sum(1), 1e-12), np.nan),
                np.where(ok, (labs * (sims > 0)).sum(1) / np.maximum((sims > 0).sum(1), 1), np.nan),
                sims.max(1), np.where(ok, [np.percentile(l_[s_ > 0], 90) if (s_ > 0).any() else np.nan for l_, s_ in zip(labs, sims)], np.nan),
                (sims > 0).sum(1)]
    F[s:s + 2000] = blk
    if s % 20000 == 0: log("knn", s)
F[~has] = np.nan
# reference-level target encoding (OOF), smoothing m
gm = y[tr].mean(); m = 5.0
R = np.full((n, 3), np.nan)
Mt = M.T.tocsr()  # refs x papers
def te_stats(mask):
    v = M[mask].T @ np.c_[y[mask], np.ones(mask.sum())]  # refs x 2: sum y, count
    return np.asarray(v)
for k in list(range(5)) + [-1]:
    msk = tr & has & ((fold != k) if k >= 0 else np.ones(n, bool))
    st = te_stats(msk); enc = (st[:, 0] + m * gm) / (st[:, 1] + m)
    rows_k = np.where((fold == k) & has)[0]
    sub = M[rows_k]
    for a, i in enumerate(rows_k):
        cols = sub.indices[sub.indptr[a]:sub.indptr[a + 1]]
        if len(cols) == 0: continue
        known = st[cols, 1] > 0
        e = enc[cols]
        R[i] = [e[known].mean() if known.any() else gm, e.max(), known.mean()]
log("ref TE done")
cov = np.c_[np.array([len(r) if r is not None else np.nan for r in refs]), has.astype(float)]
X = np.c_[F, R, cov].astype(np.float32)
names = ["bc_wmean", "bc_mean", "bc_maxsim", "bc_p90", "bc_nnb", "bc_rte_mean", "bc_rte_max", "bc_rte_known", "bc_nrefs_found", "bc_has"]
np.savez(A["--out"], X=X, names=np.array(names), ids=ids)
log("saved", A["--out"])
