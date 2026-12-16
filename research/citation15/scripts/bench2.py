"""Benchmark v2: multiple time splits x multiple test sets, constrained operating points.

Usage: python3 -I scripts/bench2.py --tag=cycleN [--k=40 --pow=3 --model=gbdt --pmin=0.56 --cmin=0.78]
Splits (train / val / test by citing-paper year):
  S1: <=2022 / 2023-24 / 2025-26     (main)
  S2: <=2019 / 2020-21 / 2022-23     (shifted time window)
Test sets per split: T100a (math50+cs50, seed A), T100b (seed B), T1000 (balanced), T300rich (>=15 refs).
Every query paper's own in/out edges are hidden; nothing newer than the query (year+1 tolerance for candidates) is used.
Operating points chosen on validation only:
  possible: max F1 subject to precision >= pmin ; certain: smallest threshold with precision >= cmin.
"""
import json, os, random, sys, time, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from placement import Placer, load, FEATURES, attach_embeddings

args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
TAG = args.get("--tag", "run")
PMIN = float(args.get("--pmin", 0.56)); CMIN = float(args.get("--cmin", 0.78))
SPLITS = args.get("--splits", "S1,S2").split(",")
t0 = time.time()
OLDPKG = "zip_extract/website-package-2026-12-12"
C, E = load("data", aux=args.get("--aux", "0") == "1", full=(OLDPKG + "/data/corpus.jsonl.gz") if args.get("--full") == "1" else None)
P = Placer(C, E, k_neigh=int(args.get("--k", 40)), n_text=int(args.get("--ntext", 150)), pow_=float(args.get("--pow", 3.0)))
for k, v in args.items():
    if k.startswith("--opt_"):
        setattr(P, k[6:], float(v))
out = P.G.out
P.ytol = int(args.get("--ytol", 1))
if args.get("--emb") == "1":
    attach_embeddings(P)
FIELD = {"Mathematics": "math", "Computer Science": "cs"}
def eligible(i):
    d = C[i]
    return d.get("abstract") and len(out.get(i, ())) >= 3 and FIELD.get(d.get("oa_field"))
src = sorted(i for i in out if eligible(i))
def pool(lo, hi): return [i for i in src if lo <= P.year[i] <= hi]
def balanced(pl, n, seed, minref=3):
    pl = [i for i in pl if len(out[i]) >= minref]; r = random.Random(seed); pl = sorted(pl); r.shuffle(pl)
    m = [i for i in pl if FIELD[C[i]["oa_field"]] == "math"][: n // 2]
    c = [i for i in pl if FIELD[C[i]["oa_field"]] == "cs"][: n - len(m)]
    return m + c
SPLITDEF = {"S1": ((0, 2022), (2023, 2024), (2025, 2026)), "S2": ((0, 2019), (2020, 2021), (2022, 2023))}
NTRAIN = int(args.get("--ntrain", 1500)); NVAL = int(args.get("--nval", 400))

cache = {}
def feats_of(q):
    if q not in cache:
        cache[q] = P.candidates(qid=q)
    return cache[q]

def prf(S, t, qs):
    tp = fp = fn = 0
    for q in qs:
        pred = {c for c, p in S[q] if p >= t}; tr = out[q]
        tp += len(pred & tr); fp += len(pred - tr); fn += len(tr - pred)
    p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
    return p, r, (2 * p * r / (p + r) if p + r else 0)

def train(trq):
    rows = []
    for q in trq:
        feats = feats_of(q); truth = out[q]; r2 = random.Random(q)
        neg = sorted(c for c in feats if c not in truth)
        rows += [(feats[c], 1) for c in feats if c in truth]
        rows += [(feats[c], 0) for c in r2.sample(neg, min(40, len(neg)))]
    P.model = None
    P.fit(rows, epochs=20, lr=0.5)
    if args.get("--model", "gbdt") == "gbdt":
        from gbdt import GBDT
        keys = [k for k in FEATURES if k != "bias"] + ["s1_p", "s1_rank"]
        X, Y = [], []
        for q in trq:
            feats = feats_of(q)
            s1 = sorted(((c, P._p(P.w, f)) for c, f in feats.items()), key=lambda t: (-t[1], t[0]))[: P.cascade_n]
            for r, (c, p1) in enumerate(s1):
                X.append([feats[c].get(k, 0.0) for k in keys[:-2]] + [p1, 1.0 / (1 + r)]); Y.append(1 if c in out[q] else 0)
        P.model = GBDT(n_trees=int(args.get("--trees", 80)), depth=int(args.get("--depth", 3)), lr=float(args.get("--glr", 0.15))).fit(X, Y, keys)

def choose_thresholds(vq):
    S = {q: P.score(feats_of(q)) for q in vq}
    grid = sorted({round(p, 4) for q in vq for _, p in S[q][:60]})
    grid = grid[:: max(1, len(grid) // 400)]
    ok = [(prf(S, t, vq), t) for t in grid]
    feas = [(m, t) for m, t in ok if m[0] >= PMIN]
    (vp, vr, vf), tpos = max(feas, key=lambda x: x[0][2]) if feas else max(ok, key=lambda x: x[0][0])
    cert = [(m, t) for m, t in ok if m[0] >= CMIN and m[1] > 0]
    (cp, cr, _), tc = min(cert, key=lambda x: x[1]) if cert else ((0, 0, 0), 1.01)
    P.t_possible, P.t_certain = tpos, max(tc, tpos)
    return dict(t_possible=tpos, val_p=round(vp, 4), val_r=round(vr, 4), val_f1=round(vf, 4), t_certain=P.t_certain, val_cert_p=round(cp, 4), val_cert_r=round(cr, 4))

def evaluate(qs, label):
    S = {q: P.score(feats_of(q)) for q in qs}
    ntrue = sum(len(out[q]) for q in qs)
    r10 = sum(len({c for c, _ in S[q][:10]} & out[q]) for q in qs) / ntrue
    rall = sum(len(set(feats_of(q)) & out[q]) for q in qs) / ntrue
    p, r, f1 = prf(S, P.t_possible, qs); pc, rc, _ = prf(S, P.t_certain, qs)
    near = tot_fp = 0
    for q in qs:
        tr = out[q]; trrefs = set().union(*(out.get(t, set()) for t in tr))
        for c, pp in S[q]:
            if pp < P.t_possible: break
            if c in tr: continue
            tot_fp += 1
            sf = C[c].get("oa_subfield") and any(C[c].get("oa_subfield") == C[t].get("oa_subfield") for t in tr)
            adj = any(c in out.get(t, ()) or t in out.get(c, ()) for t in tr)
            near += bool(sf or adj or (out.get(c, set()) & trrefs))
    tin = collections.Counter(c for q in qs for c in out[q])
    pin = collections.Counter(c for q in qs for c, pp in S[q] if pp >= P.t_possible)
    top = lambda cnt: {c for c, _ in sorted(cnt.items(), key=lambda t: (-t[1], t[0]))[:10]}
    ph = top(pin); htp = sum(1 for q in qs for c, pp in S[q] if pp >= P.t_possible and c in ph and c in out[q])
    hub_prec = htp / max(1, sum(pin[c] for c in ph))  # macro check: are predicted hubs real (not irrelevant/low-value)?
    return dict(set=label, n=len(qs), true_edges=ntrue, r10=round(r10, 4), cand_recall=round(rall, 4), precision=round(p, 4),
                recall=round(r, 4), f1=round(f1, 4), cert_p=round(pc, 4), cert_r=round(rc, 4),
                near=round(near / tot_fp, 4) if tot_fp else None, hub10=len(top(tin) & top(pin)), hub_prec=round(hub_prec, 4),
                edges_per_paper=round(sum(1 for q in qs for c, pp in S[q] if pp >= P.t_possible) / len(qs), 2))

BASE = dict(r10=0.22, precision=0.52, recall=0.15, f1=0.2335, cert_p=0.68, near=0.96)  # old model, reported values
def wins(m):
    return dict(f1=m["f1"] > BASE["f1"], r10=m["r10"] > BASE["r10"], recall=m["recall"] > BASE["recall"],
                precision=m["precision"] >= BASE["precision"], cert_p=m["cert_p"] > BASE["cert_p"],
                near=(m["near"] or 0) >= BASE["near"])

OLD = None
def old_eval(qs, label):
    """Old model (zip) stage 1 = BM25 top-10, year<=query, self excluded, on the full 50,290 corpus.
    Stage 2 (AI confirm) needs a paid/keyed LLM -> not runnable here; we report bm25_only (its documented no-AI mode)
    and the oracle upper bound (a perfect AI keeps exactly the true refs among the 10)."""
    global OLD
    if OLD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("old_network", OLDPKG + "/ai_journal_core/network.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); OLD = m.Corpus()
    tp = fp = 0; ntrue = sum(len(out[q]) for q in qs)
    for q in qs:
        d = C[q]
        cands = OLD.bm25_candidates(d.get("title") or "", d.get("abstract") or "", top_k=11, year=P.year[q], exclude_title=d.get("title"))
        ids = [c["id"] for c in cands if c["id"] != q][:10]
        h = len(set(ids) & out[q]); tp += h; fp += len(ids) - h
    r = tp / ntrue; p = tp / (tp + fp) if tp + fp else 0
    return dict(set=label, old_r10=round(r, 4), old_bm25only_P=round(p, 4), old_bm25only_F1=round(2 * p * r / (p + r) if p + r else 0, 4),
                old_oracle_F1_upper=round(2 * r / (1 + r), 4))

report = {"tag": TAG, "args": args, "splits": {}}
for sp in SPLITS:
    (tr, va, te) = SPLITDEF[sp]
    trq = balanced(pool(*tr), NTRAIN, 1); vq = balanced(pool(*va), NVAL, 2)
    tp = pool(*te)
    sets = {"T100a": balanced(tp, 100, 101), "T100b": balanced(tp, 100, 202), "T1000": balanced(tp, 1000, 303),
            "T300rich": balanced(tp, 300, 404, minref=15)}
    if args.get("--old_only") == "1":
        for name, qs in sets.items():
            o = old_eval(qs, name); report["splits"].setdefault(sp, {}).setdefault("old", []).append(o); print(sp, json.dumps(o), flush=True)
        continue
    train(trq)
    for extra in [float(x) for x in args.get("--pmins", "").split(",") if x]:  # extra operating points, same model
        PMIN = extra; thx = choose_thresholds(vq)
        for name, qs in sets.items():
            m = evaluate(qs, name); m["wins"] = wins(m); m["all_win"] = all(m["wins"].values())
            print(f"  [pmin={extra}] {name:9s} r10={m['r10']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} certP={m['cert_p']:.3f} near={m['near']} hubP={m['hub_prec']:.3f} ALLWIN={m['all_win']}", flush=True)
            report["splits"].setdefault(sp + f"_p{extra}", {"results": []})["results"].append(m)
    PMIN = float(args.get("--pmin", 0.56))
    th = choose_thresholds(vq)
    res = [evaluate(qs, name) for name, qs in sets.items()]
    for m in res:
        m["wins"] = wins(m); m["all_win"] = all(m["wins"].values())
    report["splits"][sp] = {"thresholds": th, "results": res}
    print(sp, json.dumps(th), flush=True)
    for m in res:
        print(f"  {m['set']:9s} r10={m['r10']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
              f"certP={m['cert_p']:.3f} certR={m['cert_r']:.3f} near={m['near']} hub10={m['hub10']} hubP={m['hub_prec']:.3f} e/p={m['edges_per_paper']} "
              f"ALLWIN={m['all_win']} {'' if m['all_win'] else [k for k, v in m['wins'].items() if not v]}", flush=True)
report["all_win"] = all(m["all_win"] for s in report["splits"].values() for m in s.get("results", []))
report["elapsed_s"] = round(time.time() - t0)
os.makedirs("results/pdca", exist_ok=True)
json.dump(report, open(f"results/pdca/{TAG}.json", "w"), ensure_ascii=False, indent=1)
print("ALL_WIN", report["all_win"], f"{report['elapsed_s']}s")
