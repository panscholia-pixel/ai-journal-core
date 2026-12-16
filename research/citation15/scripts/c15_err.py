"""15-year citation prediction — numeric-error evaluation (owner metric, 2026-12-14).

Main metric = numeric error of the predicted citation count itself, NOT rank correlation.
Loads a feature dump made by `scripts/c15.py --dump=...` and trains/evaluates model variants for two tracks:
  content : content only (text TF-IDF / SPECTER2 / text-kNN, reference count, length, language, topic)  = rescue track
  full    : + track-record features (venue, publisher, authors, institutions, countries, OA, type ...)  = learning track
Usage: .venv/bin/python scripts/c15_err.py --dump=data/feat/full_2011.npz --track=content --variant=l2 --tag=...
"""
import sys, os, json, time
import numpy as np
import lightgbm as lgb
from scipy.stats import spearmanr

A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
t0 = time.time()
def log(*x): print(f"[{time.time()-t0:5.0f}s]", *x, flush=True)

CONTENT_PREFIX = ("log_refs", "abs_len", "title_len", "is_en", "cat_field", "topic_score", "tetopic_", "tesubfield_",
                  "tfidf_ridge", "svd_", "tknn_", "spec_", "knn_", "tail_", "bc_")
BANDS = [(0, 1, "0-1"), (2, 5, "2-5"), (6, 20, "6-20"), (21, 100, "21-100"), (101, 1000, "101-1000"), (1001, 10**9, ">1000")]
PBINS = [(0, 0.05, "<0.05"), (0.05, 0.15, "0.05-0.15"), (0.15, 0.5, "0.15-0.5"), (0.5, 1.5, "0.5-1.5"), (1.5, 5, "1.5-5"),
         (5, 20, "5-20"), (20, 1e12, ">=20")]


def auc(score, pos):
    """P(score_pos > score_neg) with ties = 1/2 (Mann-Whitney)."""
    from scipy.stats import rankdata
    r = rankdata(score); n1 = pos.sum(); n0 = len(pos) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def err_report(p, a, mean_p=None):
    """p: predicted count (point estimate), a: actual count. mean_p: optional expected-value prediction for low-end calibration."""
    p = np.maximum(np.asarray(p, float), 0); a = np.asarray(a, float)
    e = np.log((p + 1) / (a + 1))                      # signed log error (natural log), +1 smoothing so zeros are defined
    pos = a >= 1; r = p[pos] / a[pos]                  # strict ratio where defined
    R = dict(n=int(len(a)),
             # headline numeric error
             gm_err_factor=round(float(np.exp(np.abs(e).mean())), 3),        # exp(mean |ln((p+1)/(a+1))|)
             median_err_factor=round(float(np.exp(np.median(np.abs(e)))), 3),
             mean_abs_log=round(float(np.abs(e).mean()), 4), median_abs_log=round(float(np.median(np.abs(e))), 4),
             mean_signed_log=round(float(e.mean()), 4),
             within2x=round(float((np.abs(e) <= np.log(2)).mean()), 4), within1_5x=round(float((np.abs(e) <= np.log(1.5)).mean()), 4),
             # strict ratio p/a for actual >= 1
             ratio_pct={q: round(float(np.percentile(r, q)), 3) for q in (5, 10, 25, 50, 75, 90, 95)},
             strict_within2x_a1=round(float(((r >= 0.5) & (r <= 2)).mean()), 4),
             strict_within1_5x_a1=round(float(((r >= 1 / 1.5) & (r <= 1.5)).mean()), 4),
             spearman_aux=round(float(spearmanr(p, a)[0]), 4))
    bands = []
    for lo, hi, nm in BANDS:
        m = (a >= lo) & (a <= hi)
        if not m.sum(): continue
        em = e[m]; am, pm = a[m], p[m]
        b = dict(band=nm, n=int(m.sum()), median_actual=float(np.median(am)), median_pred=round(float(np.median(pm)), 3),
                 mean_signed_log=round(float(em.mean()), 3), bias_factor=round(float(np.exp(em.mean())), 3),
                 gm_err_factor=round(float(np.exp(np.abs(em).mean())), 3), within2x=round(float((np.abs(em) <= np.log(2)).mean()), 3),
                 under_2x=round(float((em < -np.log(2)).mean()), 3), over_2x=round(float((em > np.log(2)).mean()), 3))
        if lo >= 1:
            rr = pm / am; b["median_ratio_p_over_a"] = round(float(np.median(rr)), 3)
        bands.append(b)
    R["bands"] = bands
    # low end: does the predicted value carry information at 0.03 / 0.3 / 3 scale?  (expected-value calibration)
    q = p if mean_p is None else np.maximum(np.asarray(mean_p, float), 0)
    low = []
    for lo, hi, nm in PBINS:
        m = (q >= lo) & (q < hi)
        if not m.sum(): continue
        low.append(dict(pred_bin=nm, n=int(m.sum()), mean_pred=round(float(q[m].mean()), 3), mean_actual=round(float(a[m].mean()), 3),
                        median_actual=float(np.median(a[m])), p_zero=round(float((a[m] == 0).mean()), 3),
                        p_ge3=round(float((a[m] >= 3).mean()), 3)))
    R["low_end_calibration"] = low
    R["low_end_auc"] = dict(zero_vs_ge1=round(auc(-q, a == 0), 4), le1_vs_ge3=round(auc(q[(a <= 1) | (a >= 3)], a[(a <= 1) | (a >= 3)] >= 3), 4),
                            mean_pred_by_actual={k: round(float(q[m].mean()), 3) for k, m in
                                                 (("a=0", a == 0), ("a=1", a == 1), ("a=2-5", (a >= 2) & (a <= 5)), ("a=6-20", (a >= 6) & (a <= 20)))
                                                 if m.sum()})
    return R


def brief(R):
    s = (f"gmErr×{R['gm_err_factor']} medErr×{R['median_err_factor']} w2x {R['within2x']:.3f} w1.5x {R['within1_5x']:.3f} "
         f"bias {R['mean_signed_log']:+.3f} | strict(a≥1) w2x {R['strict_within2x_a1']:.3f} med p/a {R['ratio_pct'][50]} | ")
    s += " ".join(f"[{b['band']}:{b['bias_factor']}]" for b in R["bands"])
    s += f" | AUC0 {R['low_end_auc']['zero_vs_ge1']} | sp {R['spearman_aux']}"
    return s


if __name__ == "__main__":
    D = np.load(A["--dump"], allow_pickle=False)
    names = list(D["names"]); X = D["X"]; tr, te = D["tr"], D["te"]; c = D["c15"].astype(float); yr = D["year"]
    if A.get("--merge"):  # append columns from another dump of the same rows (same order) that are missing here
        D2 = np.load(A["--merge"]); n2 = list(D2["names"]); assert (D2["ids"] == D["ids"]).all()
        add_ = [i for i, n in enumerate(n2) if n not in names]
        X = np.hstack([X, D2["X"][:, add_]]); names += [n2[i] for i in add_]
    if A.get("--drop"):
        keep = [i for i, n in enumerate(names) if not n.startswith(tuple(A["--drop"].split(",")))]
        X = X[:, keep]; names = [names[i] for i in keep]
    TRACK = A.get("--track", "full")
    if TRACK == "content":
        keep = [i for i, n in enumerate(names) if n.startswith(CONTENT_PREFIX)]
        X = X[:, keep]; names = [names[i] for i in keep]
    log("track", TRACK, "features", X.shape[1], "train", int(tr.sum()), "test", int(te.sum()))
    VAR = A.get("--variant", "l2"); TAG = A.get("--tag", f"err_{TRACK}_{VAR}")
    thr = int(A.get("--threads", 3))
    base = dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                lambda_l2=1.0, verbose=-1, seed=0, num_threads=thr)
    vy = yr[tr].max(); fit_i = tr & (yr < vy); val_i = tr & (yr == vy)
    ylog = np.log1p(c)

    def train(obj, target, extra=None):
        pp = dict(base, objective=obj, **(extra or {}))
        d1 = lgb.Dataset(X[fit_i], target[fit_i], feature_name=names, free_raw_data=False)
        d2 = lgb.Dataset(X[val_i], target[val_i], reference=d1)
        b = lgb.train(pp, d1, 5000, valid_sets=[d2], callbacks=[lgb.early_stopping(200, verbose=False)])
        n = b.best_iteration
        m = lgb.train(pp, lgb.Dataset(X[tr], target[tr], feature_name=names), int(n * 1.1))
        log(obj, extra, "iters", n)
        return b, m

    out = {}
    if all(v in ("l2", "l1", "huber") for v in VAR.split("+")):
        # one or more log-space models; '+' = average in log space
        PT, PV = [], []
        NS = int(A.get("--seeds", 1))
        for v in [v for v in VAR.split("+") for _ in range(NS)]:
            base["seed"] = len(PT); base["bagging_seed"] = len(PT); base["feature_fraction_seed"] = len(PT)
            obj = {"l2": "regression", "l1": "regression_l1", "huber": "huber"}[v]
            ex = {"alpha": 1.0} if v == "huber" else {}
            for kv in A.get("--lgb", "").split(","):
                if ":" in kv: k_, v_ = kv.split(":"); ex[k_] = float(v_) if "." in v_ else int(v_)
            b, m = train(obj, ylog, ex)
            PT.append(m.predict(X[te])); PV.append(b.predict(X[val_i]))
        pl, pv = np.mean(PT, 0), np.mean(PV, 0)
        if A.get("--qm") == "1":
            # quantile mapping fitted on the last training year (early-stopping model's val predictions -> val actual distribution)
            # w in [0,1] = how far to move toward the actual distribution (1 = full distribution matching)
            w = float(A.get("--qmw", 1.0)); ya = np.sort(ylog[val_i]); ps = np.sort(pv)
            qs = np.linspace(0, 1, 201)
            src_q, dst_q = np.quantile(ps, qs), np.quantile(ya, qs)
            src_q = np.maximum.accumulate(src_q + np.arange(len(qs)) * 1e-9)
            pl = (1 - w) * pl + w * np.interp(pl, src_q, dst_q); pv = (1 - w) * pv + w * np.interp(pv, src_q, dst_q)
        out["point"] = np.expm1(np.maximum(pl, 0)); out["val_point"] = np.expm1(np.maximum(pv, 0))
    elif VAR in ("poisson", "tweedie"):
        b, m = train(VAR, c, {"tweedie_variance_power": float(A.get("--tvp", 1.5))} if VAR == "tweedie" else None)
        out["point"] = m.predict(X[te]); out["val_point"] = b.predict(X[val_i])
    np.save(f"results/cite15/{TAG}_pred.npy", out["point"])
    R = err_report(out["point"], c[te])
    log(TAG, brief(R))
    fl = D["field"]
    Rf = {nm: err_report(out["point"][fl[te] == f], c[te][fl[te] == f]) for f, nm in
          (("https://openalex.org/fields/17", "cs"), ("https://openalex.org/fields/26", "math")) if (fl[te] == f).sum()}
    for k, v in Rf.items(): log(" ", k, brief(v))
    json.dump({"tag": TAG, "args": A, "track": TRACK, "variant": VAR, "test": R, "by_field": Rf,
               "val": err_report(out["val_point"], c[val_i])}, open(f"results/cite15/{TAG}.json", "w"), indent=1)
    log("done")
