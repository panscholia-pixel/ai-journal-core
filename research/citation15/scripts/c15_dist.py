"""15-year citation prediction — DISTRIBUTIONAL forecasts scored with proper scoring rules (owner instruction 2026-12-14 20:45).

Each model outputs a predictive pmf over citation counts on a fixed grid of cells:
  integers 0..99 one cell each, then geometric cells (x1.1) up to 300,000.
Every summary is derived from that pmf and scored with the loss it is consistent for:
  median            -> absolute error of log10(.+k)           (median is equivariant, so one median serves every k)
  E[log10(Y+k)]     -> squared error of log10(.+k)
  mean E[Y]         -> Poisson deviance (Bregman, consistent for the mean); squared error on counts (aux)
  quantiles         -> pinball loss of log10(.+k) at tau = .05 .1 .25 .5 .75 .9 .95
  80% interval      -> interval score (Gneiting & Raftery 2007) on log10(.+k), plus coverage
  full distribution -> CRPS on log10(Y+k) (exact for the discrete pmf), log score (-ln pmf(y), k-free)
k (the offset) in {0.01, 0.03, 0.1, 0.3, 1} = sensitivity analysis.
Per-paper losses are saved so any two models can be compared with paired tests (iid + venue-cluster robust).

Usage:
  .venv/bin/python scripts/c15_dist.py --dump=data/feat/full_2011.npz --track=full --model=cond --tag=d_full_cond_2011
  .venv/bin/python scripts/c15_dist.py --compare=d_full_cond_2011,d_full_clim_2011 [--clusters=data/feat/clusters_2011.npz]
models: clim | cond (L1 point model + conditional empirical residual distribution) | mc (multiclass LightGBM on count classes)
        | pool:tagA,tagB[,w] (linear pool of two saved pmfs)
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
t0 = time.time()
def log(*x): print(f"[{time.time()-t0:5.0f}s]", *x, flush=True)

KS = (0.01, 0.03, 0.1, 0.3, 1.0)
TAUS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
BANDS = [(0, 0, "0"), (1, 1, "1"), (2, 5, "2-5"), (6, 20, "6-20"), (21, 100, "21-100"), (101, 1000, "101-1000"), (1001, 10**9, ">1000")]
OUT = "results/cite15/dist"
os.makedirs(OUT, exist_ok=True)

# ---------------- grid ----------------
LO, HI = list(range(100)), list(range(100))
lo = 100
while lo < 300000:
    hi = max(lo, int(np.floor(lo * 1.1)) - 1); LO.append(lo); HI.append(hi); lo = hi + 1
LO, HI = np.array(LO, float), np.array(HI, float)
WID = HI - LO + 1; MID = (LO + HI) / 2; J = len(LO)


def cell_of(y):
    return np.clip(np.searchsorted(HI, np.asarray(y, float), side="left"), 0, J - 1)


def hist_pmf(y, w=None):
    h = np.bincount(cell_of(y), weights=w, minlength=J).astype(float)
    return h / h.sum()


# ---------------- scoring ----------------
def quantiles(P, taus):
    C = np.cumsum(P, 1)
    return np.stack([MID[np.minimum((C < t - 1e-12).sum(1), J - 1)] for t in taus], 1)


def crps_discrete(P, t, ty):
    """exact CRPS of a discrete distribution with masses P[:, j] at sorted points t[j], observed value ty (n,)."""
    e1 = (P * np.abs(t[None, :] - ty[:, None])).sum(1)
    C = np.cumsum(P, 1); S = np.cumsum(P * t[None, :], 1)
    Cm = np.concatenate([np.zeros((len(P), 1)), C[:, :-1]], 1); Sm = np.concatenate([np.zeros((len(P), 1)), S[:, :-1]], 1)
    e2 = (P * (t[None, :] * Cm - Sm)).sum(1)  # = sum_{i<j} m_i m_j (t_j - t_i) = (1/2) E|X - X'|
    return e1 - e2


def pinball(q, y, tau):
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def score(P, y, point=None):
    """returns dict of per-paper loss vectors (name -> (n,)) and summary arrays."""
    P = np.asarray(P, float); y = np.asarray(y, float)
    L, S = {}, {}
    Q = quantiles(P, TAUS); med = Q[:, TAUS.index(0.5)]
    mean = P @ MID
    S["median"], S["mean"], S["q10"], S["q90"] = med, mean, Q[:, 1], Q[:, 5]
    jy = cell_of(y)
    L["logscore"] = -np.log(np.maximum(P[np.arange(len(y)), jy] / WID[jy], 1e-300))
    mu = np.maximum(mean, 1e-9)
    L["poisson_dev_mean"] = 2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0) - (y - mu))
    L["se_mean_count"] = (mean - y) ** 2
    L["cover80"] = ((y >= Q[:, 1]) & (y <= Q[:, 5])).astype(float)
    L["cover50"] = ((y >= Q[:, 2]) & (y <= Q[:, 4])).astype(float)
    L["cover90"] = ((y >= Q[:, 0]) & (y <= Q[:, 6])).astype(float)
    for k in KS:
        f = lambda v: np.log10(np.asarray(v, float) + k)
        t = f(MID); ty = f(y)
        L[f"ae_med_k{k}"] = np.abs(f(med) - ty)
        el = P @ t
        L[f"se_elog_k{k}"] = (el - ty) ** 2
        L[f"crps_k{k}"] = crps_discrete(P, t, ty)
        L[f"pinball_k{k}"] = np.mean([pinball(f(Q[:, i]), ty, tau) for i, tau in enumerate(TAUS)], 0)
        lq, uq = f(Q[:, 1]), f(Q[:, 5])
        L[f"is80_k{k}"] = (uq - lq) + (2 / 0.2) * np.maximum(lq - ty, 0) + (2 / 0.2) * np.maximum(ty - uq, 0)
        if point is not None:
            L[f"ae_point_k{k}"] = np.abs(f(np.maximum(point, 0)) - ty)
    # randomized PIT for a discrete distribution (calibration check)
    C = np.cumsum(P, 1); Fy = C[np.arange(len(y)), jy]; Fy0 = Fy - P[np.arange(len(y)), jy]
    # within a wide cell, place y proportionally inside it
    frac = np.where(WID[jy] > 1, (y - LO[jy] + 0.5) / WID[jy], 1.0)
    Fy = Fy0 + P[np.arange(len(y)), jy] * frac; Fy0 = Fy0 + P[np.arange(len(y)), jy] * np.where(WID[jy] > 1, (y - LO[jy]) / WID[jy], 0)
    u = Fy0 + np.random.RandomState(0).rand(len(y)) * (Fy - Fy0)
    S["pit"] = u
    return L, S


def summarize(L, S, y):
    R = {k: round(float(v.mean()), 5) for k, v in L.items()}
    h = np.histogram(S["pit"], bins=10, range=(0, 1))[0] / len(y)
    R["pit_deciles"] = [round(float(x), 4) for x in h]; R["pit_max_dev"] = round(float(np.abs(h - 0.1).max()), 4)
    R["bands"] = {}
    for lo, hi, nm in BANDS:
        m = (y >= lo) & (y <= hi)
        if m.sum():
            R["bands"][nm] = dict(n=int(m.sum()), crps_k1=round(float(L["crps_k1.0"][m].mean()), 4),
                                  logscore=round(float(L["logscore"][m].mean()), 4),
                                  ae_med_k1=round(float(L["ae_med_k1.0"][m].mean()), 4),
                                  median_of_pred_median=float(np.median(S["median"][m])), median_of_pred_mean=round(float(np.median(S["mean"][m])), 3),
                                  cover80=round(float(L["cover80"][m].mean()), 3))
            R["bands"][nm]["crps_k0.01"] = round(float(L["crps_k0.01"][m].mean()), 4)
    # share of each k-loss that comes from actual = 0 papers (sensitivity of the yardstick to the offset)
    z = y == 0
    R["zero_share_of_loss"] = {f"{m}_k{k}": round(float(L[f"{m}_k{k}"][z].sum() / max(L[f"{m}_k{k}"].sum(), 1e-12)), 3)
                               for m in ("crps", "ae_med") for k in KS}
    R["frac_actual_zero"] = round(float(z.mean()), 4)
    return R


def brief(R):
    s = f"LS {R['logscore']:.4f} | CRPS k=.01 {R['crps_k0.01']:.4f} k=.1 {R['crps_k0.1']:.4f} k=1 {R['crps_k1.0']:.4f} | "
    s += f"AEmed k=.01 {R['ae_med_k0.01']:.4f} k=1 {R['ae_med_k1.0']:.4f} | PB k=1 {R['pinball_k1.0']:.4f} | IS80 k=1 {R['is80_k1.0']:.3f} "
    s += f"cov80 {R['cover80']:.3f} | PoisDev {R['poisson_dev_mean']:.3f} | PITdev {R['pit_max_dev']}"
    return s


# ---------------- paired significance ----------------
def paired(dvec, clusters=None, B=1000, seed=0):
    d = np.asarray(dvec, float); n = len(d); m = d.mean()
    se_iid = d.std(ddof=1) / np.sqrt(n)
    out = dict(mean_diff=float(m), se_iid=float(se_iid), z_iid=float(m / se_iid) if se_iid > 0 else float("inf"))
    if clusters is not None:
        _, g = np.unique(clusters, return_inverse=True); G = g.max() + 1
        sg = np.bincount(g, weights=d, minlength=G); ng = np.bincount(g, minlength=G).astype(float)
        se_cl = np.sqrt(((sg - ng * m) ** 2).sum() * G / (G - 1)) / n  # cluster-robust (CR1) SE of the mean
        rng = np.random.RandomState(seed); bs = []
        for _ in range(B):  # cluster bootstrap (resample venues with replacement)
            w = np.bincount(rng.randint(0, G, G), minlength=G).astype(float)
            bs.append((w * sg).sum() / (w * ng).sum())
        bs = np.array(bs)
        out.update(se_cluster=float(se_cl), z_cluster=float(m / se_cl) if se_cl > 0 else float("inf"), n_clusters=int(G),
                   boot_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                   boot_p_two_sided=float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))
    from scipy.stats import norm
    zc = out.get("z_cluster", out["z_iid"]); out["p_cluster_normal"] = float(2 * norm.sf(abs(zc)))
    return out


def compare(ta, tb, clusters_path=None, metrics=None):
    La, Lb = np.load(f"{OUT}/{ta}_loss.npz"), np.load(f"{OUT}/{tb}_loss.npz")
    assert (La["ids"] == Lb["ids"]).all()
    cl = None
    if clusters_path:
        Cz = np.load(clusters_path); pos = {i: n for n, i in enumerate(Cz["ids"])}
        cl = Cz["venue"][[pos[i] for i in La["ids"]]]
    metrics = metrics or ["logscore"] + [f"crps_k{k}" for k in KS] + [f"ae_med_k{k}" for k in KS] + [f"pinball_k{k}" for k in KS] + \
        [f"se_elog_k{k}" for k in KS] + [f"is80_k{k}" for k in KS] + ["poisson_dev_mean"]
    res = {}
    for mname in metrics:
        if mname not in La.files or mname not in Lb.files: continue
        r = paired(La[mname] - Lb[mname], cl)
        r["a"], r["b"] = float(La[mname].mean()), float(Lb[mname].mean())
        res[mname] = r
        print(f"{mname:18s} A {r['a']:.5f} B {r['b']:.5f} diff {r['mean_diff']:+.5f} ({100*r['mean_diff']/max(abs(r['b']),1e-12):+.2f}%) "
              f"z_iid {r['z_iid']:+.1f}" + (f" z_venue {r['z_cluster']:+.1f} CI95 [{r['boot_ci95'][0]:+.5f},{r['boot_ci95'][1]:+.5f}] p {r['p_cluster_normal']:.2g}" if cl is not None else ""),
              flush=True)
    json.dump(res, open(f"{OUT}/cmp_{ta}__vs__{tb}.json", "w"), indent=1)
    return res


def smooth_matrix(h):
    from scipy.stats import norm
    lo_e, hi_e = np.log1p(LO - 0.5), np.log1p(HI + 0.5); ctr = np.log1p(MID)
    M = norm.cdf((hi_e[None, :] - ctr[:, None]) / h) - norm.cdf((lo_e[None, :] - ctr[:, None]) / h)
    M = M / M.sum(1, keepdims=True)
    tmin = float(A.get("--smooth_min", 0))  # only smooth mass sitting in cells with count >= tmin (sparse tail); keep the dense low end exact
    if tmin > 0:
        keep = MID < tmin; M[keep] = 0; M[keep, np.where(keep)[0]] = 1
    return M


# ---------------- models ----------------
COARSE = [0, 1, 2, 3, 4, 5, 7, 10, 14, 20, 29, 43, 65, 100, 160, 300, 700]  # class lower bounds


def main():
    import lightgbm as lgb
    from c15_err import CONTENT_PREFIX
    D = np.load(A["--dump"], allow_pickle=False)
    names = list(D["names"]); X = D["X"]; tr, te = D["tr"], D["te"]; c = D["c15"].astype(float); yr = D["year"]; ids = D["ids"]
    TRACK = A.get("--track", "full")
    if TRACK == "content":
        keep = [i for i, n in enumerate(names) if n.startswith(CONTENT_PREFIX)]
        X = X[:, keep]; names = [names[i] for i in keep]
    MODEL = A["--model"]; TAG = A.get("--tag", f"d_{TRACK}_{MODEL}")
    thr = int(A.get("--threads", 3))
    vy = yr[tr].max(); fit_i = tr & (yr < vy); val_i = tr & (yr == vy)
    log("track", TRACK, "model", MODEL, "features", X.shape[1], "train", int(tr.sum()), "test", int(te.sum()))
    clim = hist_pmf(c[tr])
    eps = float(A.get("--eps", 0.002))  # floor mixture with the climatological pmf (keeps log score finite)
    point = None
    base = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                lambda_l2=1.0, verbose=-1, seed=0, num_threads=thr)

    if MODEL == "clim":
        P = np.tile(clim, (int(te.sum()), 1))
    elif MODEL == "cond":
        # L1 (conditional median of log1p) point model; predictive distribution = empirical distribution of the actual counts of the
        # K calibration papers whose out-of-sample point prediction is closest (calibration = last training year, early-stopping model)
        obj = A.get("--obj", "regression_l1"); ylog = np.log1p(c)
        pp = dict(base, objective=obj)
        b = lgb.train(pp, lgb.Dataset(X[fit_i], ylog[fit_i]), 5000, valid_sets=[lgb.Dataset(X[val_i], ylog[val_i])],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        n_it = b.best_iteration
        m = lgb.train(pp, lgb.Dataset(X[tr], ylog[tr]), int(n_it * 1.1))
        pv, pt = b.predict(X[val_i]), m.predict(X[te]); log("point model iters", n_it)
        cal_y = c[val_i]
        if A.get("--calib") == "loyo":  # out-of-sample predictions for EVERY training year (train on the other years, same #iters)
            pv_all = np.zeros(int(tr.sum())); ytr = yr[tr]; Xtr = X[tr]; ltr = ylog[tr]
            for Y in np.unique(ytr):
                mm = lgb.train(pp, lgb.Dataset(Xtr[ytr != Y], ltr[ytr != Y]), int(n_it * 1.1))
                pv_all[ytr == Y] = mm.predict(Xtr[ytr == Y]); log("loyo", Y)
            pv, cal_y = pv_all, c[tr]
        point = np.expm1(np.maximum(pt, 0))
        K = int(A.get("--K", 800))
        o = np.argsort(pv); sv = pv[o]; cv = cell_of(cal_y[o])
        cum = np.zeros((len(o) + 1, J)); cum[1:] = np.cumsum(np.eye(J, dtype=np.float32)[cv], 0)
        pos = np.searchsorted(sv, pt); lo_ = np.clip(pos - K // 2, 0, len(o) - K); hi_ = lo_ + K
        P = (cum[hi_] - cum[lo_]) / K
        del cum
    elif MODEL == "mc":
        cls_lo = np.array(COARSE, float); ncls = len(COARSE)
        cl = np.searchsorted(cls_lo, c, side="right") - 1
        # within-class shape = training histogram of counts inside each class
        shape = np.zeros((ncls, J)); jc = cell_of(c[tr])
        for k_ in range(ncls):
            h = np.bincount(jc[cl[tr] == k_], minlength=J).astype(float) + 1e-3 * ((MID >= cls_lo[k_]) & (MID < (cls_lo[k_ + 1] if k_ + 1 < ncls else 1e9)))
            shape[k_] = h / h.sum()
        pp = dict(base, objective="multiclass", num_class=ncls, learning_rate=float(A.get("--lr", 0.05)), num_leaves=int(A.get("--leaves", 31)),
                  min_data_in_leaf=60)
        b = lgb.train(pp, lgb.Dataset(X[fit_i], cl[fit_i]), 3000, valid_sets=[lgb.Dataset(X[val_i], cl[val_i])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        n_it = b.best_iteration; log("mc iters", n_it, "val mlogloss", round(b.best_score["valid_0"]["multi_logloss"], 4))
        m = lgb.train(pp, lgb.Dataset(X[tr], cl[tr]), int(n_it * 1.1))
        P = m.predict(X[te]) @ shape
    elif MODEL == "qr":
        # LightGBM quantile regression on log1p at 20 levels -> monotone CDF -> pmf on the grid
        taus = np.arange(0.025, 1.0, 0.05); ylog = np.log1p(c); Q = []
        for tau in taus:
            pp = dict(base, objective="quantile", alpha=float(tau), learning_rate=0.05)
            b = lgb.train(pp, lgb.Dataset(X[fit_i], ylog[fit_i]), 3000, valid_sets=[lgb.Dataset(X[val_i], ylog[val_i])],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            m = lgb.train(pp, lgb.Dataset(X[tr], ylog[tr]), max(int(b.best_iteration * 1.1), 10))
            Q.append(m.predict(X[te])); log("qr tau", round(tau, 3), "iters", b.best_iteration)
        Q = np.maximum.accumulate(np.maximum(np.array(Q).T, 0), 1)  # (n, 20) non-crossing
        edges = np.log1p(HI + 0.5)
        # CDF: 0 below q_.025 - tail, linear in tau between quantiles, exponential-ish tails beyond the outer quantiles
        span = np.maximum(Q[:, -1] - Q[:, -3], 0.05)
        qx = np.concatenate([np.maximum(Q[:, :1] - span[:, None], -1), Q, Q[:, -1:] + 2 * span[:, None]], 1)
        tx = np.concatenate([[0.0], taus, [1.0]])
        qx = qx + np.arange(qx.shape[1])[None, :] * 1e-7
        F = np.stack([np.interp(edges, qx[i], tx) for i in range(len(qx))])
        F[:, -1] = 1.0
        P = np.diff(np.concatenate([np.zeros((len(F), 1)), F], 1), axis=1); P = np.maximum(P, 0)
    elif MODEL == "wpool":
        # mixture weights fitted by EM (= maximum log score of the linear pool) on an EARLIER split's out-of-sample pmfs,
        # then applied to this split's component pmfs. --tune=tagA_2010,tagB_2010 --apply=tagA_2011,tagB_2011
        tune, apply_ = A["--tune"].split(","), A["--apply"].split(",")
        Lt = np.load(f"{OUT}/{tune[0]}_loss.npz"); yt = Lt["y"]; jt = cell_of(yt)
        dens = np.stack([np.load(f"{OUT}/{t}_pmf.npy")[np.arange(len(yt)), jt].astype(float) for t in tune], 1)
        w = np.ones(len(tune)) / len(tune)
        for _ in range(500):
            r = dens * w; r /= r.sum(1, keepdims=True); w_new = r.mean(0)
            if np.abs(w_new - w).max() < 1e-7: break
            w = w_new
        log("pool weights", dict(zip(apply_, np.round(w, 4).tolist())))
        P = sum(wi * np.load(f"{OUT}/{t}_pmf.npy").astype(float) for wi, t in zip(w, apply_))
        eps = 0.0
    elif MODEL.startswith("pool:"):
        parts = MODEL[5:].split(",")
        if len(parts) == 3 and parts[2].replace(".", "").isdigit():
            w = float(parts[2]); P = w * np.load(f"{OUT}/{parts[0]}_pmf.npy").astype(float) + (1 - w) * np.load(f"{OUT}/{parts[1]}_pmf.npy").astype(float)
        else:  # equal-weight linear pool of any number of saved pmfs
            P = sum(np.load(f"{OUT}/{t}_pmf.npy").astype(float) for t in parts) / len(parts)
        eps = 0.0  # components already floored
    else:
        raise SystemExit("unknown model")
    h = float(A.get("--smooth", 0))
    if h > 0:  # Gaussian kernel smoothing in log1p space (keeps 0/1/2 almost separate, smooths the sparse tail)
        P = P @ smooth_matrix(h)
    P = (1 - eps) * P + eps * clim[None, :]
    P = P / P.sum(1, keepdims=True)
    y = c[te]
    L, S = score(P, y, point)
    R = summarize(L, S, y)
    log(TAG, brief(R))
    if point is not None:
        log("  continuous L1 point AE:", " ".join(f"k={k}: {L[f'ae_point_k{k}'].mean():.4f}" for k in KS))
    np.save(f"{OUT}/{TAG}_pmf.npy", P.astype(np.float32))
    np.savez(f"{OUT}/{TAG}_loss.npz", ids=ids[te], y=y, **{k: v.astype(np.float32) for k, v in L.items()},
             median=S["median"], mean=S["mean"], q10=S["q10"], q90=S["q90"])
    json.dump({"tag": TAG, "args": A, "track": TRACK, "model": MODEL, "test": R}, open(f"{OUT}/{TAG}.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    if "--compare" in A:
        a, b = A["--compare"].split(",")
        compare(a, b, A.get("--clusters"))
    else:
        main()
