#!/bin/bash
# R1: retrain the three wpool3 components with reference features, pool with the frozen baseline (2010-fitted) weights.
set -e; cd "$(dirname "$0")/.."; P=.venv/bin/python
for Y in 2011 2010; do
  [ -f data/feat/fullR1_$Y.npz ] || nice $P scripts/c15_refs_feats.py --dump=data/feat/full_$Y.npz --out=data/feat/fullR1_$Y.npz
  for T in full content; do
    D="--dump=data/feat/fullR1_$Y.npz --track=$T"
    [ -f results/cite15/dist/r1_${T}_condT_$Y.json ] || nice $P scripts/c15_dist.py $D --model=cond --smooth=0.2 --smooth_min=20 --tag=r1_${T}_condT_$Y
    [ -f results/cite15/dist/r1_${T}_mc2_$Y.json ] || nice $P scripts/c15_dist.py $D --model=mc --lr=0.02 --leaves=63 --tag=r1_${T}_mc2_$Y
    [ -f results/cite15/dist/r1_${T}_qr_$Y.json ] || nice $P scripts/c15_dist.py $D --model=qr --tag=r1_${T}_qr_$Y
    B=d_${T}; TU=--tune=${B}_condT_2010,${B}_mc2_2010,${B}_qr_2010; DU=data/feat/full_$Y.npz
    $P scripts/c15_dist.py --dump=$DU --track=$T --model=wpool $TU --apply=${B}_condT_$Y,${B}_mc2_$Y,${B}_qr_$Y --tag=base_${T}_wpool3_$Y
    $P scripts/c15_dist.py --dump=$DU --track=$T --model=wpool $TU --apply=r1_${T}_condT_$Y,r1_${T}_mc2_$Y,r1_${T}_qr_$Y --tag=r1_${T}_wpool3_$Y
    echo "== COMPARE $T $Y"; $P scripts/c15_dist.py --compare=r1_${T}_wpool3_$Y,base_${T}_wpool3_$Y --clusters=data/feat/clusters_$Y.npz
  done
done
echo R1-ALL-DONE
