"""Deterministic network placement for a new paper (no LLM).

Approach ("my approach", developed blind to the website package zip):
  1. Text retrieval: TF-IDF (unigram + bigram, sublinear tf, cosine) over title+abstract.
  2. Network collaborative filtering: papers textually close to the new paper
     ("neighbours") vote for the papers they cite. The big gain over pure text
     search: true references that share little vocabulary with the new paper
     are still reached through what its neighbours cite.
  3. A learned ranker (logistic regression, pure Python) combines text,
     network and time features into P(edge). Edges are emitted with weight
     classes: "certain" / "possible" (non-binary, as HANDOVER section 4 requires).

Time safety: when placing a paper of year Y, only papers with year <= Y+1 are
used as neighbours/candidates and in-degree counts only citations made by
papers of year <= Y. The query paper's own in/out edges are never used.
Everything is deterministic: same input -> same output.
"""
from __future__ import annotations

import gzip
import json
import math
import numpy as np
import re
from collections import defaultdict

STOP = set("""a an the of and or in on for to with by from at as is are was were be been being this that these those
we our us it its their they them which who whom whose what when where how why than then there here such
can may might will would should could also not no nor but if else so into onto over under via per each
both all any some many much more most less least other another same new novel paper study show shows shown
present presents propose proposed proposes result results use used using based approach method methods
problem problems give gives given obtain obtained prove proves proved provide provides first two one three
i ii iii et al e g ie eg main well known paper""".split())

TOK = re.compile(r"[a-z][a-z0-9\-]+")


def stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def tokens(text: str) -> list[str]:
    ws = [stem(w.strip("-")) for w in TOK.findall(text.lower())]
    ws = [w for w in ws if w and w not in STOP and len(w) > 2]
    return ws + [a + "_" + b for a, b in zip(ws, ws[1:])]


class TextIndex:
    def __init__(self, docs: dict[str, str]):
        self.ids = list(docs)
        df = defaultdict(int)
        toks = {}
        for i in self.ids:
            t = tokens(docs[i])
            toks[i] = t
            for w in set(t):
                df[w] += 1
        n = len(self.ids)
        # drop hapax terms and near-stopwords
        self.idf = {w: math.log(n / c) for w, c in df.items() if 2 <= c <= 0.2 * n}
        self.vec = {}
        self.post = defaultdict(list)
        for i in self.ids:
            self.vec[i] = v = self.vectorize_tokens(toks[i])
            for w, x in v.items():
                self.post[w].append((i, x))

    def vectorize_tokens(self, toks):
        tf = defaultdict(int)
        for w in toks:
            if w in self.idf:
                tf[w] += 1
        v = {w: (1 + math.log(c)) * self.idf[w] for w, c in tf.items()}
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / nrm for w, x in v.items()}

    def search(self, qvec, allowed=None, exclude=(), top=300, return_all=False):
        sc = defaultdict(float)
        for w, qx in qvec.items():
            for i, x in self.post.get(w, ()):
                sc[i] += qx * x
        for e in exclude:
            sc.pop(e, None)
        items = sc.items() if allowed is None else ((i, s) for i, s in sc.items() if allowed(i))
        top_items = sorted(items, key=lambda t: (-t[1], t[0]))[:top]
        return (top_items, sc) if return_all else top_items


class Graph:
    def __init__(self, edges, year):
        self.out = defaultdict(set)
        self.inn = defaultdict(set)
        for s, t in edges:
            self.out[s].add(t)
            self.inn[t].add(s)
        self.year = year

    def indeg_until(self, t, y, exclude_src=()):
        return sum(1 for s in self.inn.get(t, ()) if (self.year.get(s) or 0) <= y and s not in exclude_src)


FEATURES = ["bias", "text", "text_rank", "cf", "cf_cnt", "cf_top", "coupling", "indeg", "gap", "gap_neg", "in_text",
            "cf_rank", "cf_rel", "text_rel", "cf2", "text_x_cf", "indeg_x_cf",
            "citer_mean", "citer_max", "citer_top3", "ref_mean", "citer_rel", "cocit_cf", "cocit_tx", "cocit_cnt",
            "title_sim", "qabs_ctitle", "lift", "local_cnt", "prf", "prf_cnt", "prf_rel", "esim", "esim_rank", "ecf", "ecf_cnt"]


class Placer:
    def __init__(self, corpus: dict[str, dict], edges: list[tuple[str, str]], k_neigh=40, n_text=150, pow_=1.0):
        self.C = corpus
        self.year = {i: (d.get("year") or 0) for i, d in corpus.items()}
        self.ytol = 1  # candidate year tolerance (0 = strictly not newer than the query, same as old model)
        self.aux = {i for i, d in corpus.items() if d.get("aux")}  # expansion papers: CF neighbours only, never candidates
        self.T = TextIndex({i: (d.get("title") or "") + ". " + (d.get("abstract") or "") for i, d in corpus.items()})
        self.G = Graph(edges, self.year)
        self.k_neigh = k_neigh
        self.n_text = n_text
        self.pow = pow_
        self.w = None  # ranker weights
        self.t_possible = 0.5
        self.t_certain = 0.8
        self.model = None
        self.cascade_n = 100
        self.use_cocit = 0.0
        self.use_title = 0.0
        self.use_lift = 0.0
        self.use_prf = 0.0
        self.use_emb = 0.0
        self.eidx = {}
        self._tvec = {}

    # ---------- candidate generation + features ----------
    def candidates(self, qid=None, text=None, year=None, hide_edges_of=None):
        """Return {cand_id: feature dict}. qid: corpus paper being re-placed (its edges are hidden)."""
        if text is None:
            d = self.C[qid]
            text = (d.get("title") or "") + ". " + (d.get("abstract") or "")
            year = self.year[qid]
        qvec = self.T.vectorize_tokens(tokens(text))
        hide = hide_edges_of if hide_edges_of is not None else qid
        citers_of_q = self.G.inn.get(hide, set()) if hide else set()
        ylim = year + self.ytol
        allowed = lambda i: self.year[i] <= ylim
        hits, allsc = self.T.search(qvec, allowed, exclude=(qid,) if qid else (), top=max(self.n_text, self.k_neigh * 3, 260 if self.use_lift else 0) + (200 if self.aux else 0), return_all=True)
        # neighbours: textually close, older-or-same papers, never a paper that cites q (no future leak)
        neigh = [(i, s) for i, s in hits if i not in citers_of_q and self.year[i] <= year][: self.k_neigh]
        feats = {}
        for r, (i, s) in enumerate([h for h in hits if h[0] not in self.aux][: self.n_text]):
            feats[i] = {"text": s, "text_rank": 1.0 / (1 + r), "in_text": 1.0}
        top_s = neigh[0][1] if neigh else 1.0
        nset = {i for i, _ in neigh}
        for r, (n, s) in enumerate(neigh):
            ws = (s / (top_s or 1.0)) ** self.pow
            for c in self.G.out.get(n, ()):
                if c == qid or self.year.get(c, 9999) > ylim:
                    continue
                f = feats.setdefault(c, {"text": 0.0, "text_rank": 0.0, "in_text": 0.0})
                f["cf"] = f.get("cf", 0.0) + ws
                f["cf_cnt"] = f.get("cf_cnt", 0.0) + 1
                if r < 10:
                    f["cf_top"] = f.get("cf_top", 0.0) + ws
        if self.use_emb and qid in self.eidx:
            # SPECTER2 semantic neighbours (vote with their references) + semantic candidates
            sims = self.E @ self.E[self.eidx[qid]]
            okn = (self.eyear <= year); okc = (self.eyear <= ylim) & ~self.eaux
            sims_n = np.where(okn, sims, -9.0); sims_n[self.eidx[qid]] = -9.0
            for x in citers_of_q:
                j = self.eidx.get(x)
                if j is not None: sims_n[j] = -9.0
            top = np.argpartition(-sims_n, self.k_neigh)[: self.k_neigh]; top = top[np.argsort(-sims_n[top])]
            s0 = max(float(sims_n[top[0]]), 1e-6); ev = defaultdict(float); ec = defaultdict(int)
            for r, j in enumerate(top):
                n = self.eids[j]; ws = max(float(sims_n[j]) / s0, 0.0) ** (self.pow * 4)
                for c in self.G.out.get(n, ()):
                    if c == qid or self.year.get(c, 9999) > ylim:
                        continue
                    ev[c] += ws; ec[c] += 1
            for c, v in ev.items():  # memory: only add new candidates backed by >=2 semantic neighbours
                if c in feats or ec[c] >= 2:
                    f = feats.setdefault(c, {"text": 0.0, "text_rank": 0.0, "in_text": 0.0})
                    f["ecf"] = v; f["ecf_cnt"] = ec[c]
            sims_c = np.where(okc, sims, -9.0); sims_c[self.eidx[qid]] = -9.0
            topc = np.argpartition(-sims_c, 50)[:50]; topc = topc[np.argsort(-sims_c[topc])]
            for r, j in enumerate(topc):
                f = feats.setdefault(self.eids[j], {"text": 0.0, "text_rank": 0.0, "in_text": 0.0})
                f["esim_rank"] = 1.0 / (1 + r)
            for c, f in feats.items():
                j = self.eidx.get(c)
                f["esim"] = float(sims[j]) if j is not None else 0.0
                f["ecf"] = math.log1p(f.get("ecf", 0.0)); f["ecf_cnt"] = math.log1p(f.get("ecf_cnt", 0.0))
        for c, f in feats.items():
            outs = self.G.out.get(c, set())
            f["coupling"] = len(outs & nset) / (1 + len(nset))
            if f["text"] == 0.0:
                f["text"] = sum(qvec.get(w, 0) * x for w, x in self.T.vec.get(c, {}).items())
            exc = (hide,) if hide else ()
            f["indeg"] = math.log1p(self.G.indeg_until(c, year, exc))
            g = year - self.year.get(c, year)
            f["gap"] = math.log1p(max(g, 0))
            f["gap_neg"] = 1.0 if g < 0 else 0.0
            f["cf"] = math.log1p(f.get("cf", 0.0))
            f["cf_cnt"] = math.log1p(f.get("cf_cnt", 0.0))
            f["cf_top"] = math.log1p(f.get("cf_top", 0.0))
            f["bias"] = 1.0
        # 2-hop: what the neighbours' references cite (co-citation context), weighted
        cf_sorted = sorted(((f["cf"], c) for c, f in feats.items() if f["cf"] > 0), reverse=True)[:30]
        cf2 = defaultdict(float)
        for v, c in cf_sorted:
            for c2 in self.G.out.get(c, ()):
                if c2 in feats:
                    cf2[c2] += v
        mx_cf = cf_sorted[0][0] if cf_sorted else 1.0
        mx_tx = max((f["text"] for f in feats.values()), default=1.0) or 1.0
        rank = {c: r for r, (_, _, c) in enumerate(sorted(((-f["cf"], -f["text"], c) for c, f in feats.items())))}
        # citation-context similarity: is q like the papers that cite c / that c cites?
        best_citer = 1e-9
        for c, f in feats.items():
            sims = sorted((allsc.get(x, 0.0) for x in self.G.inn.get(c, ())
                           if x != hide and x not in citers_of_q and self.year.get(x, 9999) <= year), reverse=True)
            f["citer_max"] = sims[0] if sims else 0.0
            f["citer_top3"] = sum(sims[:3]) / 3
            f["citer_mean"] = sum(sims) / len(sims) if sims else 0.0
            refs = self.G.out.get(c, ())
            f["ref_mean"] = sum(allsc.get(x, 0.0) for x in refs) / len(refs) if refs else 0.0
            best_citer = max(best_citer, f["citer_top3"])
        if self.use_cocit:
            # co-citation coherence: true references tend to be cited together (only citers <= query year)
            def citers(c):
                return {x for x in self.G.inn.get(c, ()) if x != hide and x not in citers_of_q and self.year.get(x, 9999) <= year}
            top_cf = [c for _, c in sorted(((-f["cf"], c) for c, f in feats.items()))[:20]]
            top_tx = [c for _, c in sorted(((-f["text"], c) for c, f in feats.items()))[:20]]
            ci = {c: citers(c) for c in set(top_cf) | set(top_tx)}
            for c, f in feats.items():
                mine = citers(c)
                if not mine:
                    f["cocit_cf"] = f["cocit_tx"] = f["cocit_cnt"] = 0.0
                    continue
                a = [len(mine & ci[o]) / (len(mine | ci[o]) or 1) for o in top_cf if o != c]
                b = [len(mine & ci[o]) / (len(mine | ci[o]) or 1) for o in top_tx if o != c]
                f["cocit_cf"] = sum(a) / (len(a) or 1)
                f["cocit_tx"] = sum(b) / (len(b) or 1)
                f["cocit_cnt"] = sum(1 for o in top_cf if o != c and mine & ci[o]) / 20
        if self.use_title:
            qt = self.T.vectorize_tokens(tokens(text.split(". ", 1)[0]))
            for c, f in feats.items():
                tv = self._tvec.get(c)
                if tv is None:
                    tv = self._tvec[c] = self.T.vectorize_tokens(tokens(self.C[c].get("title") or ""))
                f["title_sim"] = sum(qt.get(w, 0) * x for w, x in tv.items())
                f["qabs_ctitle"] = sum(qvec.get(w, 0) * x for w, x in tv.items())
        if self.use_lift:
            wide = [i for i, s_ in hits if i not in citers_of_q and self.year[i] <= year][:200]
            if len(wide) < 200:
                wide = [i for i, s_ in sorted(allsc.items(), key=lambda t: (-t[1], t[0]))
                        if i != qid and i not in citers_of_q and self.year[i] <= year][:200]
            loc = defaultdict(int)
            for n in wide:
                for c in self.G.out.get(n, ()):
                    loc[c] += 1
            for c, f in feats.items():
                lc = loc.get(c, 0)
                f["local_cnt"] = math.log1p(lc)
                f["lift"] = lc / (1.0 + math.expm1(f["indeg"]))
        if self.use_prf:
            # graph pseudo-relevance feedback: provisional reference list = top-10 by a fixed heuristic;
            # papers citing >=2 of them have a similar reference list and vote again.
            h = sorted(((-(f["cf"] / mx_cf + f["text"] / mx_tx + f["citer_top3"] / best_citer), c) for c, f in feats.items()))
            seeds = [c for _, c in h[:10]]
            wx = defaultdict(int)
            for sd in seeds:
                for x in self.G.inn.get(sd, ()):
                    if x != hide and x not in citers_of_q and self.year.get(x, 9999) <= year:
                        wx[x] += 1
            voters = {x: v - 1 for x, v in wx.items() if v >= 2}
            tot = sum(voters.values()) or 1
            votes = defaultdict(float); vcnt = defaultdict(int)
            for x, v in voters.items():
                for c in self.G.out.get(x, ()):
                    if c != qid and self.year.get(c, 9999) <= ylim:
                        votes[c] += v; vcnt[c] += 1
            mx = max(votes.values(), default=1.0)
            # expand candidate set with the strongest PRF votes
            for c, v in sorted(votes.items(), key=lambda t: (-t[1], t[0]))[:100]:
                if c not in feats:
                    f = {"text": sum(qvec.get(w, 0) * x for w, x in self.T.vec.get(c, {}).items()), "text_rank": 0.0, "in_text": 0.0,
                         "cf": 0.0, "cf_cnt": 0.0, "cf_top": 0.0, "bias": 1.0}
                    f["coupling"] = len(self.G.out.get(c, set()) & nset) / (1 + len(nset))
                    f["indeg"] = math.log1p(self.G.indeg_until(c, year, (hide,) if hide else ()))
                    g = year - self.year.get(c, year)
                    f["gap"] = math.log1p(max(g, 0)); f["gap_neg"] = 1.0 if g < 0 else 0.0
                    for k in ("cf_rank", "cf_rel", "cf2", "text_x_cf", "indeg_x_cf", "citer_mean", "citer_max", "citer_top3", "ref_mean"):
                        f.setdefault(k, 0.0)
                    f["text_rel"] = f["text"] / mx_tx
                    sims = sorted((allsc.get(x, 0.0) for x in self.G.inn.get(c, ())
                                   if x != hide and x not in citers_of_q and self.year.get(x, 9999) <= year), reverse=True)
                    f["citer_max"] = sims[0] if sims else 0.0
                    f["citer_top3"] = sum(sims[:3]) / 3
                    f["citer_mean"] = sum(sims) / len(sims) if sims else 0.0
                    if self.use_lift:
                        f["local_cnt"] = 0.0; f["lift"] = 0.0
                    feats[c] = f
            for c, f in feats.items():
                f["prf"] = math.log1p(votes.get(c, 0.0) / tot * 100)
                f["prf_cnt"] = math.log1p(vcnt.get(c, 0))
                f["prf_rel"] = votes.get(c, 0.0) / mx
        for c, f in feats.items():
            f["citer_rel"] = f["citer_top3"] / best_citer
            f["cf_rank"] = 1.0 / (1 + rank.get(c, len(rank)))
            f["cf_rel"] = f["cf"] / mx_cf
            f["text_rel"] = f["text"] / mx_tx
            f["cf2"] = math.log1p(cf2.get(c, 0.0))
            f["text_x_cf"] = f["text_rel"] * f["cf_rel"]
            f["indeg_x_cf"] = f["indeg"] * f["cf_rel"]
        return feats

    # ---------- ranker ----------
    @staticmethod
    def _p(w, f):
        z = sum(w[k] * f.get(k, 0.0) for k in FEATURES)
        return 1 / (1 + math.exp(-max(-30, min(30, z))))

    def fit(self, train_rows, epochs=30, lr=0.1, l2=1e-4):
        """train_rows: list of (features, label). Plain full-batch gradient descent with feature scaling."""
        mu = {k: sum(f.get(k, 0) for f, _ in train_rows) / len(train_rows) for k in FEATURES}
        sd = {k: (math.sqrt(sum((f.get(k, 0) - mu[k]) ** 2 for f, _ in train_rows) / len(train_rows)) or 1.0) for k in FEATURES}
        mu["bias"], sd["bias"] = 0.0, 1.0
        X = [([(f.get(k, 0) - mu[k]) / sd[k] for k in FEATURES], y) for f, y in train_rows]
        pos = sum(y for _, y in X)
        wpos = (len(X) - pos) / max(pos, 1) ** 1  # balance classes
        wpos = min(wpos, 20.0)
        w = [0.0] * len(FEATURES)
        for ep in range(epochs * 10):
            g = [0.0] * len(w)
            for x, y in X:
                z = sum(a * b for a, b in zip(w, x))
                p = 1 / (1 + math.exp(-max(-30, min(30, z))))
                cw = wpos if y else 1.0
                d = (p - y) * cw
                for j, xj in enumerate(x):
                    g[j] += d * xj
            n = len(X)
            w = [wj - lr * (gj / n + l2 * wj) for wj, gj in zip(w, g)]
        # fold scaling back into raw-feature weights
        raw = {k: w[j] / sd[k] for j, k in enumerate(FEATURES)}
        raw["bias"] = w[0] - sum(w[j] * mu[k] / sd[k] for j, k in enumerate(FEATURES) if k != "bias")
        self.w = raw
        return raw

    def score(self, feats):
        s1 = sorted(((c, self._p(self.w, f)) for c, f in feats.items()), key=lambda t: (-t[1], t[0]))
        if getattr(self, "model", None) is None:
            return s1
        # cascade: GBDT re-ranks the stage-1 top-N; the rest keep tiny scores below every stage-2 score
        ks = self.model.keys[:-2]  # last two keys are the stage-1 score and rank
        n = self.cascade_n
        head = [(c, self.model.predict_proba([feats[c].get(k, 0.0) for k in ks] + [p1, 1.0 / (1 + r)]))
                for r, (c, p1) in enumerate(s1[:n])]
        head.sort(key=lambda t: (-t[1], t[0]))
        return head + [(c, p1 * 1e-3) for c, p1 in s1[n:]]

    def place(self, qid=None, text=None, year=None):
        ranked = self.score(self.candidates(qid=qid, text=text, year=year))
        edges = [(c, p, "certain" if p >= self.t_certain else "possible") for c, p in ranked if p >= self.t_possible]
        return ranked, edges


def load(data_dir="data", aux=False, full=None):
    import glob
    C = {}
    for l in gzip.open(f"{data_dir}/corpus_oa.jsonl.gz", "rt"):
        d = json.loads(l)
        C[d["id"]] = d
    E = []
    if full:  # the old package's 50,290-paper corpus: add the arXiv distractors as candidates (no edges, never queries)
        for l in gzip.open(full, "rt"):
            d = json.loads(l)
            if d["id"] not in C:
                C[d["id"]] = {"id": d["id"], "title": d.get("title") or "", "abstract": d.get("abstract") or "", "year": d.get("year") or 0, "distractor": True}
    if aux:
        for fn in sorted(glob.glob(f"{data_dir}/citers_p*.jsonl.gz")):
            try:
                for l in gzip.open(fn, "rt"):
                    d = json.loads(l)
                    if d["id"] in C or not d.get("year"): continue
                    C[d["id"]] = {"id": d["id"], "title": d["title"], "abstract": d["abstract"], "year": d["year"], "aux": True}
                    E += [(d["id"], t) for t in d["refs"]]
            except (EOFError, OSError):
                pass
    for l in gzip.open(f"{data_dir}/edges.jsonl.gz", "rt"):
        e = json.loads(l)
        if e["source_id"] in C and e["target_id"] in C:
            E.append((e["source_id"], e["target_id"]))
    return C, E


def attach_embeddings(P, emb_path="data/place_emb.npy", ids_path="data/place_ids.json"):
    """Load SPECTER2 vectors for corpus papers into a Placer (rows restricted to papers present in P.C)."""
    E = np.load(emb_path).astype(np.float32); ids = json.load(open(ids_path))
    keep = [k for k, i in enumerate(ids) if i in P.C]
    P.E = E[keep]; P.E /= (np.linalg.norm(P.E, axis=1, keepdims=True) + 1e-9)
    P.eids = [ids[k] for k in keep]; P.eidx = {i: k for k, i in enumerate(P.eids)}
    P.eyear = np.array([P.year.get(i, 0) for i in P.eids]); P.eaux = np.array([i in P.aux for i in P.eids])
    P.use_emb = 1.0
