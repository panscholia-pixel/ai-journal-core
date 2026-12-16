#!/bin/bash
# wait for the snapshot pass, retry missing files, then merge and run R1
cd "$(dirname "$0")/.."; L=results/logs
while kill -0 $1 2>/dev/null; do sleep 20; done
for k in 1 2 3; do
  grep -q "stopped True" $L/snapshot_refs.log && { echo "ACCESS/BILLING STOP in snapshot"; exit 2; }
  .venv/bin/python scripts/fetch_snapshot_refs.py --threads=6 >> $L/snapshot_refs.log 2>&1 && break
done
n=$(ls data/snapshot/pre2012/*.parquet | wc -l); echo "shards $n / 1898"; [ "$n" = 1898 ] || { echo INCOMPLETE; tail -n 5 $L/snapshot_refs.log; exit 3; }
.venv/bin/python scripts/merge_refs.py > $L/merge_refs.log 2>&1 || { echo MERGE-FAILED; tail -n 5 $L/merge_refs.log; exit 4; }
grep coverage $L/merge_refs.log
scripts/run_r1.sh > $L/r1.log 2>&1 || { echo R1-FAILED; tail -n 8 $L/r1.log; exit 5; }
grep -E "COMPARE|logscore |crps_k1.0|poisson" $L/r1.log
