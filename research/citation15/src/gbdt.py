"""Tiny deterministic gradient-boosted trees (logistic loss), pure Python, histogram splits."""
import math


class GBDT:
    def __init__(self, n_trees=80, depth=3, lr=0.15, n_bins=24, min_leaf=40, l2=1.0, loss="logistic", colsample=1.0, seed=0):
        self.loss, self.colsample, self.seed = loss, colsample, seed
        self.n_trees, self.depth, self.lr, self.n_bins, self.min_leaf, self.l2 = n_trees, depth, lr, n_bins, min_leaf, l2
        self.trees, self.base, self.edges, self.keys = [], 0.0, [], []

    def _bin(self, x, j):
        e = self.edges[j]
        lo, hi = 0, len(e)
        while lo < hi:  # number of edges < x  (bisect_left)
            m = (lo + hi) // 2
            if e[m] < x:
                lo = m + 1
            else:
                hi = m
        return lo

    def fit(self, X, y, keys):
        self.keys = keys
        n, d = len(X), len(keys)
        self.edges = []
        for j in range(d):
            col = sorted(r[j] for r in X)
            e = sorted(set(col[int(n * q / self.n_bins)] for q in range(1, self.n_bins)))
            self.edges.append(e)
        B = [[self._bin(r[j], j) for j in range(d)] for r in X]
        import random as _r
        rng = _r.Random(self.seed)
        if self.loss == "logistic":
            pos = sum(y)
            self.base = math.log(max(pos, 1) / max(n - pos, 1))
        else:
            self.base = sum(y) / n
        F = [self.base] * n
        for t in range(self.n_trees):
            g, h = [], []
            for i in range(n):
                if self.loss == "logistic":
                    p = 1 / (1 + math.exp(-F[i]))
                    g.append(p - y[i]); h.append(max(p * (1 - p), 1e-6))
                else:
                    g.append(F[i] - y[i]); h.append(1.0)
            self._cols = sorted(rng.sample(range(d), max(1, int(d * self.colsample))))
            tree = self._build(B, g, h, list(range(n)), 0)
            self.trees.append(tree)
            for i in range(n):
                F[i] += self.lr * self._pred_tree_b(tree, B[i])
        return self

    def _leaf(self, g, h, idx):
        return -sum(g[i] for i in idx) / (sum(h[i] for i in idx) + self.l2)

    def _build(self, B, g, h, idx, dep):
        if dep >= self.depth or len(idx) < 2 * self.min_leaf:
            return ("L", self._leaf(g, h, idx))
        G = sum(g[i] for i in idx); H = sum(h[i] for i in idx)
        base = G * G / (H + self.l2)
        best = (0.0, None, None)
        for j in getattr(self, "_cols", range(len(self.keys))):
            nb = len(self.edges[j]) + 1
            hg = [0.0] * nb; hh = [0.0] * nb; hc = [0] * nb
            for i in idx:
                b = B[i][j]; hg[b] += g[i]; hh[b] += h[i]; hc[b] += 1
            gl = hl = 0.0; cl = 0
            for b in range(nb - 1):
                gl += hg[b]; hl += hh[b]; cl += hc[b]
                if cl < self.min_leaf or len(idx) - cl < self.min_leaf:
                    continue
                gain = gl * gl / (hl + self.l2) + (G - gl) ** 2 / (H - hl + self.l2) - base
                if gain > best[0] + 1e-12:
                    best = (gain, j, b)
        if best[1] is None:
            return ("L", self._leaf(g, h, idx))
        _, j, b = best
        L = [i for i in idx if B[i][j] <= b]; R = [i for i in idx if B[i][j] > b]
        return ("S", j, b, self._build(B, g, h, L, dep + 1), self._build(B, g, h, R, dep + 1))

    def _pred_tree_b(self, node, brow):
        while node[0] == "S":
            node = node[3] if brow[node[1]] <= node[2] else node[4]
        return node[1]

    def predict(self, row):
        br = [self._bin(row[j], j) for j in range(len(self.keys))]
        return self.base + self.lr * sum(self._pred_tree_b(t, br) for t in self.trees)

    def predict_proba(self, row):
        br = [self._bin(row[j], j) for j in range(len(self.keys))]
        z = self.base + self.lr * sum(self._pred_tree_b(t, br) for t in self.trees)
        return 1 / (1 + math.exp(-max(-30, min(30, z))))

    def to_json(self):
        return {"keys": self.keys, "edges": self.edges, "base": self.base, "lr": self.lr, "trees": self.trees}

    @classmethod
    def from_json(cls, d):
        m = cls(); m.keys, m.edges, m.base, m.lr = d["keys"], d["edges"], d["base"], d["lr"]
        def tup(n):
            return ("L", n[1]) if n[0] == "L" else ("S", n[1], n[2], tup(n[3]), tup(n[4]))
        m.trees = [tup(t) for t in d["trees"]]
        return m
