"""Placement benchmark (time split). Usage: python3 -I scripts/bench_placement.py [--ntest 100]
Train: citing papers <=2022, Validation: 2023-2024 (threshold tuning), Test: 2025-2026.
Each query paper's own in/out edges are hidden while it is placed."""
import json, random, sys, time, collections, math
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from placement import Placer, load, FEATURES

args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
NTRAIN = int(args.get("--ntrain", 1200)); NVAL = int(args.get("--nval", 400)); NTEST = int(args.get("--ntest", 1000))
t0 = time.time()
C, E = load("data")
P = Placer(C, E, k_neigh=int(args.get("--k", 40)), n_text=int(args.get("--ntext", 150)), pow_=float(args.get("--pow", 1.0)))
print(f"index built {time.time()-t0:.0f}s, papers={len(C)} edges={len(E)}", flush=True)
out = P.G.out
FIELD = {"Mathematics": "math", "Computer Science": "cs"}

def eligible(i):
    d = C[i]
    return d.get("abstract") and len(out.get(i, ())) >= 3 and FIELD.get(d.get("oa_field"))

src = sorted(i for i in out if eligible(i))
rnd = random.Random(12)
def pick(lo, hi, n, balanced=True):
    pool = [i for i in src if lo <= P.year[i] <= hi]
    rnd.shuffle(pool)
    if not balanced:
        return pool[:n]
    m = [i for i in pool if FIELD[C[i]["oa_field"]] == "math"][: n // 2]
    c = [i for i in pool if FIELD[C[i]["oa_field"]] == "cs"][: n - len(m)]
    return m + c
train, val, test = pick(0, 2022, NTRAIN), pick(2023, 2024, NVAL), pick(2025, 2026, NTEST)
test100 = test[:50] if False else None
print("train/val/test", len(train), len(val), len(test), flush=True)

def featurize(qs):
    res = {}
    for q in qs:
        res[q] = P.candidates(qid=q)
    return res

# ---- train ----
Ftr = featurize(train)
rows = []
for q, feats in Ftr.items():
    truth = out[q]
    neg = sorted(c for c in feats if c not in truth)
    r2 = random.Random(q)
    for c in feats:
        if c in truth:
            rows.append((feats[c], 1))
    for c in r2.sample(neg, min(40, len(neg))):
        rows.append((feats[c], 0))
print(f"stage1 rows {len(rows)} pos {sum(y for _,y in rows)} ({time.time()-t0:.0f}s)", flush=True)
w = P.fit(rows, epochs=20, lr=0.5)
print("stage1 weights", {k: round(v, 3) for k, v in w.items()}, flush=True)
if args.get("--model") == "gbdt":
    from gbdt import GBDT
    keys = [k for k in FEATURES if k != "bias"] + ["s1_p", "s1_rank"]
    X, Y = [], []
    for q, feats in Ftr.items():
        s1 = sorted(((c, P._p(P.w, f)) for c, f in feats.items()), key=lambda t: (-t[1], t[0]))[: P.cascade_n]
        for r, (c, p1) in enumerate(s1):
            X.append([feats[c].get(k, 0.0) for k in keys[:-2]] + [p1, 1.0 / (1 + r)]); Y.append(1 if c in out[q] else 0)
    print(f"stage2 rows {len(X)} pos {sum(Y)}", flush=True)
    P.model = GBDT(n_trees=int(args.get("--trees", 80))).fit(X, Y, keys)
    json.dump(P.model.to_json(), open(args.get("--out", "results/x.json").replace(".json", "_model.json"), "w"))
    print(f"stage2 trained ({time.time()-t0:.0f}s)", flush=True)

# ---- validation: tune thresholds (micro F1; certain = precision >= 0.8 if reachable) ----
Fva = featurize(val)
Sva = {q: P.score(f) for q, f in Fva.items()}
def prf(S, t, qs):
    tp = fp = fn = 0
    for q in qs:
        pred = {c for c, p in S[q] if p >= t}
        tr = out[q]
        tp += len(pred & tr); fp += len(pred - tr); fn += len(tr - pred)
    p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
    return p, r, (2 * p * r / (p + r) if p + r else 0)
grid = [i / 100 for i in range(5, 100)]
best = max(grid, key=lambda t: prf(Sva, t, val)[2])
cert = next((t for t in grid if prf(Sva, t, val)[0] >= 0.8), 0.95)
P.t_possible, P.t_certain = best, max(cert, best)
print("val best t", best, prf(Sva, best, val), "certain t", P.t_certain, prf(Sva, P.t_certain, val), flush=True)

# ---- test ----
def evaluate(qs, label):
    F = featurize(qs)
    S = {q: P.score(f) for q, f in F.items()}
    ntrue = sum(len(out[q]) for q in qs)
    rec = {}
    for k in (10, 20, 50, 100, 10**9):
        rec[k] = sum(len({c for c, _ in S[q][:k]} & out[q]) for q in qs) / ntrue
    # pure-text baseline (same index, no network)
    txt10 = 0
    for q in qs:
        tx = sorted(F[q].items(), key=lambda t: (-t[1]["text"], t[0]))[:10]
        txt10 += len({c for c, _ in tx} & out[q])
    p, r, f1 = prf(S, P.t_possible, qs)
    pc, rc, _ = prf(S, P.t_certain, qs)
    # nearness of false-positive edges
    near = tot_fp = 0
    for q in qs:
        tr = out[q]
        for c, pp in S[q]:
            if pp < P.t_possible: break
            if c in tr: continue
            tot_fp += 1
            sf = C[c].get("oa_subfield") and any(C[c].get("oa_subfield") == C[t].get("oa_subfield") for t in tr)
            adj = any(c in out.get(t, ()) or t in out.get(c, ()) for t in tr)
            share = bool(out.get(c, set()) & set().union(*(out.get(t, set()) for t in tr)))
            near += bool(sf or adj or share)
    # hubs: in-degree among this query set, predicted vs true
    tin = collections.Counter(c for q in qs for c in out[q])
    pin = collections.Counter(c for q in qs for c, pp in S[q] if pp >= P.t_possible)
    top_t = [c for c, _ in sorted(tin.items(), key=lambda t: (-t[1], t[0]))[:10]]
    top_p = [c for c, _ in sorted(pin.items(), key=lambda t: (-t[1], t[0]))[:10]]
    res = dict(set=label, n=len(qs), true_edges=ntrue, recall_at={str(k if k < 10**9 else 'all'): round(v, 4) for k, v in rec.items()},
               text_only_recall10=round(txt10 / ntrue, 4), precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4),
               certain_precision=round(pc, 4), certain_recall=round(rc, 4),
               fp_near_rate=round(near / tot_fp, 4) if tot_fp else None,
               hub_top10_overlap=len(set(top_t) & set(top_p)),
               avg_pred_edges=round(sum(1 for q in qs for c, pp in S[q] if pp >= P.t_possible) / len(qs), 2))
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res

results = [evaluate(test[:50] + test[NTEST // 2: NTEST // 2 + 50], "test100 (math50+cs50)"), evaluate(test, f"test{len(test)}")]
json.dump({"weights": w, "t_possible": P.t_possible, "t_certain": P.t_certain, "results": results},
          open(args.get("--out", "results/placement_v1.json"), "w"), ensure_ascii=False, indent=1)
print(f"done {time.time()-t0:.0f}s")
