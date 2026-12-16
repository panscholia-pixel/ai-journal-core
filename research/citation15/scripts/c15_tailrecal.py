"""D7: upper-tail recalibration of wpool3. Tilt P'_j ∝ P_j * exp(b * max(0, log1p(m) - c) * log1p(mid_j)), m = predicted median.
(b, c) fitted on the 2010 split (max log score), applied unchanged to 2011. Usage: --track=full|content"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c15_dist as D
A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a); TR = A.get("--track", "full"); O = D.OUT
comps = ["condT", "mc2", "qr"]
def load(year):
    y = np.load(f"{O}/d_{TR}_condT_{year}_loss.npz")["y"].astype(float)
    return y, [np.load(f"{O}/d_{TR}_{c}_{year}_pmf.npy").astype(float) for c in comps]
y10, C10 = load(2010); j = D.cell_of(y10)
dens = np.stack([c[np.arange(len(y10)), j] for c in C10], 1); w = np.ones(3) / 3
for _ in range(500):
    r = dens * w; r /= r.sum(1, keepdims=True); w = r.mean(0)
P10 = sum(wi * c for wi, c in zip(w, C10)); del C10
P11 = np.load(f"{O}/d_{TR}_wpool3_2011_pmf.npy").astype(float); y11 = np.load(f"{O}/d_{TR}_wpool3_2011_loss.npz")["y"].astype(float)
lm = np.log1p(D.MID)
def med(P): return D.MID[np.minimum((np.cumsum(P, 1) < 0.5 - 1e-12).sum(1), D.J - 1)]
def tilt(P, b, c):
    s = b * np.maximum(0, np.log1p(med(P)) - c)
    T = P * np.exp(s[:, None] * (lm[None, :] - lm.max())); return T / T.sum(1, keepdims=True)
def ls(P, y):
    jj = D.cell_of(y); return -np.log(np.maximum(P[np.arange(len(y)), jj] / D.WID[jj], 1e-300))
base10 = ls(P10, y10).mean(); best = (base10, 0.0, 0.0)
for c in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
    for b in [0.02, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3]:
        v = ls(tilt(P10, b, c), y10).mean()
        if v < best[0]: best = (v, b, c)
print("pool w 2010", np.round(w, 3), "2010 LS base", round(base10, 5), "best", best, flush=True)
_, b, c = best
L0, S0 = D.score(P11, y11); P1 = tilt(P11, b, c); L1, S1 = D.score(P1, y11)
res = {"b": b, "c": c}
for m in ["logscore", "crps_k0.01", "crps_k0.1", "crps_k1.0", "ae_med_k1.0", "se_elog_k1.0", "pinball_k1.0", "is80_k1.0", "poisson_dev_mean"]:
    d = L1[m] - L0[m]; se = d.std(ddof=1) / np.sqrt(len(d))
    res[m] = dict(base=round(float(L0[m].mean()), 5), new=round(float(L1[m].mean()), 5), rel_pct=round(float(100 * d.mean() / L0[m].mean()), 3), z=round(float(d.mean() / se), 2))
    print(m, res[m], flush=True)
md = S0["median"]; top = md >= 61
res["top_group"] = dict(n=int(top.sum()), p_gt_q90_before=round(float((y11[top] > S0["q90"][top]).mean()), 3), p_gt_q90_after=round(float((y11[top] > S1["q90"][top]).mean()), 3),
                        mean_pred_before=round(float(S0["mean"][top].mean()), 1), mean_pred_after=round(float(S1["mean"][top].mean()), 1), mean_actual=round(float(y11[top].mean()), 1))
print(res["top_group"])
json.dump(res, open(f"results/cite15/dist/d7_tailrecal_{TR}.json", "w"), indent=1)
np.save(f"{O}/d_{TR}_wpool3T_2011_pmf.npy", P1.astype(np.float32))
