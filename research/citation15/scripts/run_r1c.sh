#!/bin/bash
set -e; cd "$(dirname "$0")/.."; P=.venv/bin/python
while pgrep -f "[s]cripts/r1_ablate.py" >/dev/null; do sleep 10; done
$P - <<'X'
import numpy as np
for Y in (2011, 2010):
    D = dict(np.load(f"data/feat/fullR1_{Y}.npz")); nm = list(D["names"]); X = D["X"]; n = X[:, nm.index("bc_log_n")]
    X[:, nm.index("log_refs")] = np.where(np.isfinite(n), n, 0); b = [i for i, k in enumerate(nm) if not k.startswith("bc_")]; r = [i for i, k in enumerate(nm) if k != "bc_log_n"]
    o = {k: v for k, v in D.items() if k not in ("X", "names")}
    for a, ix in (("base", b), ("r1c", r)): np.savez(f"data/feat/c_{a}_{Y}.npz", X=X[:, ix], names=np.array(nm)[ix], **o)
X
for Y in 2011 2010; do for T in content full; do
  B=d_${T}; TU=--tune=${B}_condT_2010,${B}_mc2_2010,${B}_qr_2010
  for a in base r1c; do
    D="--dump=data/feat/c_${a}_$Y.npz --track=$T"; G=c_${a}_${T}
    nice $P scripts/c15_dist.py $D --model=cond --smooth=0.2 --smooth_min=20 --tag=${G}_condT_$Y
    nice $P scripts/c15_dist.py $D --model=mc --lr=0.02 --leaves=63 --tag=${G}_mc2_$Y
    nice $P scripts/c15_dist.py $D --model=qr --tag=${G}_qr_$Y
    $P scripts/c15_dist.py $D --model=wpool $TU --apply=${G}_condT_$Y,${G}_mc2_$Y,${G}_qr_$Y --tag=${G}_wpool3_$Y
  done
  echo "== COMPARE $T $Y"; $P scripts/c15_dist.py --compare=c_r1c_${T}_wpool3_$Y,c_base_${T}_wpool3_$Y --clusters=data/feat/clusters_$Y.npz
done; done
sed 's/("r1","base")/("r1c","base")/; s/{p}_{T}_wpool3/c_{p}_{T}_wpool3/' scripts/r1_subgroups.py > scripts/r1c_subgroups.py; $P scripts/r1c_subgroups.py
echo R1C-DONE
