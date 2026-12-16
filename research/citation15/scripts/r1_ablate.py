"""Which part of the R1 gain is genuine reference content and which is a coverage artefact? Writes ablated dumps and trains cond (L1 + conditional pmf)."""
import numpy as np, subprocess, sys
D0 = {Y: dict(np.load(f"data/feat/fullR1_{Y}.npz")) for Y in (2011, 2010)}
V = {  # name -> keep(feature names, has) ; 'mask' removes every trace of coverage differences: bc_ = NaN pattern kept only through log_refs==0
 "cov": lambda n: n in ("bc_log_n",),
 "label": lambda n: n in ("bc_wmean","bc_mean","bc_maxsim","bc_p90","bc_shrunk","bc_nnb","bc_rte_mean","bc_rte_max","bc_rte_known","bc_rte_logn"),
 "impact": lambda n: n.startswith(("bc_pop","bc_rec","bc_age")),
 "nocov": lambda n: n != "bc_log_n"}
for Y, D in D0.items():
    nm = list(D["names"]); h = D["bc_has"]; lr = D["X"][:, nm.index("log_refs")] > 0
    for v, f in V.items():
        k = [i for i, n in enumerate(nm) if not n.startswith("bc_") or f(n)]; X = D["X"][:, k].copy(); n2 = [nm[i] for i in k]
        if v == "nocov":  # fill papers without merged references with the median of papers with references: missingness is no longer visible
            for j, n in enumerate(n2):
                if n.startswith("bc_"): x = X[:, j]; x[~np.isfinite(x)] = np.nanmedian(x)
        np.savez(f"data/feat/tmp_ab.npz", **{**{q: D[q] for q in ("y","tr","te","c15","year","field","ids")}, "X": X, "names": np.array(n2)})
        for T in ("content", "full"):
            subprocess.run([sys.executable, "scripts/c15_dist.py", "--dump=data/feat/tmp_ab.npz", f"--track={T}", "--model=cond", "--smooth=0.2", "--smooth_min=20", f"--tag=ab_{v}_{T}_{Y}"], check=True, stdout=subprocess.DEVNULL)
sys.path.insert(0, "scripts"); from c15_dist import paired
for T in ("content", "full"):
    for Y, D in D0.items():
        b = np.load(f"results/cite15/dist/d_{T}_condT_{Y}_loss.npz"); C = np.load(f"data/feat/clusters_{Y}.npz"); cp = {i: n for n, i in enumerate(C["ids"])}; g = C["venue"][[cp[i] for i in b["ids"]]]
        p = {i: n for n, i in enumerate(D["ids"])}; h = D["bc_has"][[p[i] for i in b["ids"]]]
        for v in ("r1", *V):
            a = np.load(f"results/cite15/dist/{'r1_'+T+'_condT_'+str(Y) if v=='r1' else 'ab_'+v+'_'+T+'_'+str(Y)}_loss.npz"); o = []
            for m, l in ((h | True, "all"), (h, "refs"), (~h, "norefs")):
                k = "crps_k1.0"; r = paired((a[k] - b[k])[m], g[m], B=50); o.append(f"{l} {100*r['mean_diff']/b[k][m].mean():+.2f}% (z {r['z_cluster']:+.1f})")
            print(T, Y, f"{v:7s}", " | ".join(o), flush=True)
