"""H2 analysis: LLM direct forecast vs / on top of wpool3 (pre-registered in docs/PDCA_LOG.md Cycle H2)."""
import sys, os, json, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c15_dist as D
from bn_analyze_lib import cv_tilt
def num(v):
    try: return max(0.0, float(v))
    except Exception: return np.nan
C = {}
for l in open("data/bn/cite.jsonl"):
    r = json.loads(l); c = r.get("cite") or {}
    m, lo, hi = num(c.get("predicted_citations_15y")), num(c.get("low_estimate")), num(c.get("high_estimate"))
    if not np.isnan(m): C[r["id"]] = (m, lo if not np.isnan(lo) else m, hi if not np.isnan(hi) else m)
res = {"n_valid": len(C)}
for track in ("full", "content"):
    Z = np.load(f"results/cite15/dist/d_{track}_wpool3_2011_loss.npz", allow_pickle=True)
    Pm = np.load(f"results/cite15/dist/d_{track}_wpool3_2011_pmf.npy", mmap_mode="r"); pos = {p: n for n, p in enumerate(Z["ids"])}
    sel = [p for p in C if p in pos]; rows = np.array([pos[p] for p in sel])
    P = np.asarray(Pm[rows], float); y = Z["y"][rows].astype(float); L0, S0 = D.score(P, y)
    m = np.array([C[p][0] for p in sel]); lo = np.array([min(C[p][1], C[p][0]) for p in sel]); hi = np.array([max(C[p][2], C[p][0]) for p in sel])
    out = {"n": len(sel), "spearman_llm_y": round(spearmanr(m, y)[0], 4), "spearman_wpool_median_y": round(spearmanr(S0["median"], y)[0], 4),
           "spearman_llm_pit": round(spearmanr(m, S0["pit"])[0], 4), "llm_median_of_pred": float(np.median(m)), "actual_median": float(np.median(y))}
    for k in (0.01, 1.0):
        f = lambda v: np.log10(v + k)
        out[f"ae_k{k}"] = dict(llm=round(float(np.abs(f(m) - f(y)).mean()), 4), wpool3=round(float(L0[f"ae_med_k{k}"].mean()), 4))
        lq, uq, ty = f(lo), f(hi), f(y)
        out[f"is80_k{k}"] = dict(llm=round(float(((uq - lq) + 10 * np.maximum(lq - ty, 0) + 10 * np.maximum(ty - uq, 0)).mean()), 4), wpool3=round(float(L0[f"is80_k{k}"].mean()), 4))
    out["llm_cover80"] = round(float(((y >= lo) & (y <= hi)).mean()), 3)
    for name, fv in (("llm_logmed", np.log1p(m)), ("llm_logwidth", np.log1p(hi) - np.log1p(lo))):
        Pn, betas = cv_tilt(P, y, fv); L1, _ = D.score(Pn, y); o = {"betas": betas}
        for sub, msk in (("all", np.ones(len(y), bool)), ("y_le_100", y <= 100)):
            for met in ("logscore", "crps_k0.01", "crps_k1.0", "ae_med_k1.0"):
                d = (L1[met] - L0[met])[msk]; se = d.std(ddof=1) / np.sqrt(len(d))
                o[f"{sub}_{met}"] = dict(rel_pct=round(float(100 * d.mean() / L0[met][msk].mean()), 3), z=round(float(d.mean() / se), 2))
        out[name] = o
    res[track] = out; print(track, json.dumps(out, indent=0), flush=True)
json.dump(res, open("results/bn/h2_analysis.json", "w"), indent=1)
