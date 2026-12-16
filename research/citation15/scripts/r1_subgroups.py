import numpy as np, sys
sys.path.insert(0,"scripts"); from c15_dist import paired
for T in ("full","content"):
  for Y in (2011,2010):
    a,b=[np.load(f"results/cite15/dist/{p}_{T}_wpool3_{Y}_loss.npz") for p in ("r1","base")]; D=np.load(f"data/feat/fullR1_{Y}.npz"); C=np.load(f"data/feat/clusters_{Y}.npz")
    assert (a["ids"]==b["ids"]).all(); pos={i:n for n,i in enumerate(D["ids"])}; ix=[pos[i] for i in a["ids"]]; h=D["bc_has"][ix]; cp={i:n for n,i in enumerate(C["ids"])}; v=C["venue"][[cp[i] for i in a["ids"]]]; y=a["y"]
    for nm,m in (("refs",h),("no refs",~h),("y>100",y>100)):
      o=[]
      for k in ("logscore","crps_k1.0"): r=paired((a[k]-b[k])[m],v[m]); o.append(f"{k} {100*r['mean_diff']/b[k][m].mean():+.2f}% z {r['z_cluster']:+.1f}")
      print(T,Y,nm,m.sum(),*o,"medians",np.median(a["median"][m]),np.median(b["median"][m]),"cov80",a["cover80"][m].mean().round(3))
