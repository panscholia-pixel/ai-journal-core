"""H1 analysis: does AI-judged bottleneck resolution add information about the 15y citation count beyond wpool3?
Pre-registered in docs/PDCA_LOG.md (Cycle H1). Usage: .venv/bin/python scripts/bn_analyze.py [--tags=data/bn/tags.jsonl] [--tau=0.7]"""
import sys, os, json
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c15_dist as D

A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
TAGS = A.get("--tags", "data/bn/tags.jsonl"); TAUS_M = [0.6, 0.7, 0.8]; MAIN_TAU = 0.7
R = {}
for l in open(TAGS):
    r = json.loads(l); bn = r.get("bn")
    if isinstance(bn, list): R[r["id"]] = [b for b in bn if isinstance(b, dict) and b.get("name")]
ids_all = list(R)
print("tagged", len(ids_all))

# ---- embed bottleneck names (MiniLM mean pooling) ----
names, owner, role = [], [], []
for i, pid in enumerate(ids_all):
    for b in R[pid]:
        names.append(str(b["name"]).strip().lower()); owner.append(i); role.append(str(b.get("role", "unknown")).lower())
owner, role = np.array(owner), np.array(role)
cache = "data/bn/name_emb.npz"
emb = None
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)
    if list(z["names"]) == names: emb = z["emb"]
if emb is None:
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2"); mdl = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(names), 256):
            bt = tok(names[s:s + 256], padding=True, truncation=True, max_length=32, return_tensors="pt")
            h = mdl(**bt).last_hidden_state; m = bt["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1); out.append(torch.nn.functional.normalize(e, dim=1).numpy())
    emb = np.concatenate(out) if out else np.zeros((0, 384)); np.savez(cache, names=np.array(names, dtype=object), emb=emb)
S = emb @ emb.T if len(names) else np.zeros((0, 0))

def feats(tau):
    n = len(ids_all); n_res = np.zeros(n); n_has = np.zeros(n); n_all = np.zeros(n); demand = np.zeros(n)
    hasmask = np.isin(role, ["has", "mixed", "unknown"])
    for k in range(len(names)):
        i = owner[k]; n_all[i] += 1
        if role[k] == "has": n_has[i] += 1
        w = 1.0 if role[k] == "resolves" else (0.5 if role[k] == "mixed" else 0.0)
        if w == 0: continue
        n_res[i] += w
        match = (S[k] >= tau) & hasmask & (owner != i)
        demand[i] += w * np.log1p(len(np.unique(owner[match])))
    return dict(n_res=n_res, demand=demand, n_has=n_has, n_all=n_all)

def tilt(P, z, beta):
    T = P * np.exp(beta * z[:, None] * np.log1p(D.MID)[None, :]); return T / T.sum(1, keepdims=True)

def logscore(P, y):
    j = D.cell_of(y); return -np.log(np.maximum(P[np.arange(len(y)), j] / D.WID[j], 1e-300))

def cv_tilt(P, y, f, folds=5, seed=0):
    grid = np.round(np.arange(-0.6, 0.6001, 0.01), 3)
    fold = np.random.RandomState(seed).randint(0, folds, len(y)); Pn = np.zeros_like(P); betas = []
    for k in range(folds):
        tr, te = fold != k, fold == k
        mu, sd = f[tr].mean(), f[tr].std() + 1e-12; ztr, zte = (f[tr] - mu) / sd, (f[te] - mu) / sd
        ls = [logscore(tilt(P[tr], ztr, b), y[tr]).mean() for b in grid]
        b = grid[int(np.argmin(ls))]; betas.append(float(b)); Pn[te] = tilt(P[te], zte, b)
    return Pn, betas

res = {"n_tagged": len(ids_all), "n_names": len(names),
       "role_counts": {r: int((role == r).sum()) for r in np.unique(role)},
       "frac_papers_no_bn": round(float(np.mean([len(R[p]) == 0 for p in ids_all])), 3)}
for track in ("full", "content"):
    Z = np.load(f"results/cite15/dist/d_{track}_wpool3_2011_loss.npz", allow_pickle=True)
    Pm = np.load(f"results/cite15/dist/d_{track}_wpool3_2011_pmf.npy", mmap_mode="r")
    pos = {p: n for n, p in enumerate(Z["ids"])}
    sel = [p for p in ids_all if p in pos]; rows = np.array([pos[p] for p in sel]); ia = np.array([ids_all.index(p) for p in sel])
    P = np.asarray(Pm[rows], float); y = Z["y"][rows].astype(float)
    L0, S0 = D.score(P, y); res[f"{track}_n_test"] = len(sel)
    res[f"{track}_base"] = {k: round(float(L0[k].mean()), 5) for k in ("logscore", "crps_k1.0", "crps_k0.01", "ae_med_k1.0")}
    for tau in TAUS_M:
        F = feats(tau)
        for name, fv in F.items():
            if tau != MAIN_TAU and name != "demand": continue
            f = fv[ia]; key = f"{track}_{name}" + ("" if tau == MAIN_TAU else f"_tau{tau}")
            rho, p = spearmanr(f, y); rp, pp = spearmanr(f, S0["pit"])
            Pn, betas = cv_tilt(P, y, f); L1, _ = D.score(Pn, y)
            out = dict(spearman_y=round(rho, 4), p_y=float(f"{p:.2g}"), spearman_pit=round(rp, 4), p_pit=float(f"{pp:.2g}"), betas=betas,
                       mean=round(float(f.mean()), 3), frac_pos=round(float((f > 0).mean()), 3))
            for m in ("logscore", "crps_k0.01", "crps_k0.1", "crps_k1.0", "ae_med_k1.0", "pinball_k1.0"):
                d = L1[m] - L0[m]; se = d.std(ddof=1) / np.sqrt(len(d))
                out[m] = dict(delta=round(float(d.mean()), 6), rel_pct=round(float(100 * d.mean() / L0[m].mean()), 3), z=round(float(d.mean() / se), 2) if se > 0 else 0.0)
            res[key] = out
            print(key, json.dumps({k: out[k] for k in ("spearman_y", "spearman_pit", "betas")}), "LS", out["logscore"], "CRPS1", out["crps_k1.0"], flush=True)
os.makedirs("results/bn", exist_ok=True)
json.dump(res, open(A.get("--out", "results/bn/h1_analysis.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict) or k.endswith("base") or k == "role_counts"}))
