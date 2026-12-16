#!/bin/bash
# R1c after the 21:15 interruption: same commands as run_r1c.sh, skipping every component whose json (written last) exists.
set -e; cd "$(dirname "$0")/.."; P=.venv/bin/python; O=results/cite15/dist
exec 9>results/logs/.r1c.lock; flock -n 9 || { echo already running; exit 1; }
d(){ t=$1; shift; [ -f $O/$t.json ] || nice $P scripts/c15_dist.py "$@" --tag=$t; }
for Y in 2011 2010; do for T in content full; do
  B=d_${T}; TU=--tune=${B}_condT_2010,${B}_mc2_2010,${B}_qr_2010
  for a in base r1c; do
    D="--dump=data/feat/c_${a}_$Y.npz --track=$T"; G=c_${a}_${T}
    d ${G}_condT_$Y $D --model=cond --smooth=0.2 --smooth_min=20
    d ${G}_mc2_$Y $D --model=mc --lr=0.02 --leaves=63
    d ${G}_qr_$Y $D --model=qr
    d ${G}_wpool3_$Y $D --model=wpool $TU --apply=${G}_condT_$Y,${G}_mc2_$Y,${G}_qr_$Y
  done
  echo "== COMPARE $T $Y"; $P scripts/c15_dist.py --compare=c_r1c_${T}_wpool3_$Y,c_base_${T}_wpool3_$Y --clusters=data/feat/clusters_$Y.npz
done; done
sed 's/("r1","base")/("r1c","base")/; s/{p}_{T}_wpool3/c_{p}_{T}_wpool3/' scripts/r1_subgroups.py > scripts/r1c_subgroups.py; $P scripts/r1c_subgroups.py
echo R1C-DONE
