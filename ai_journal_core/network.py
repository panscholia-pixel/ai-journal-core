"""第3層ネットワーク（決定的処理。AI処理とは分離して単体テスト可能）。

- 同梱コーパス（論文）と客観的引用関係（辺リスト）を読み込む
- BM25候補生成（API不要）
- 位置指標: 入次数・出次数・ハブ順位（百分位）・孤立度
- シナジー提案: 配置辺の相手と共通の隣接を持つ2ホップ論文
  （ボトルネックを解消しうる／補完的な論文の候補。方法を明記する）
- 生きている評価の入口: 新規論文と辺を追加して指標を再計算する
"""
import collections
import gzip
import json
import math
import os
import re

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PKG_DIR, "data")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]{1,}")


def tokenize(text):
    return _TOKEN_RE.findall((text or "").lower())


def compress_abstract(text, words=60):
    return " ".join((text or "").split()[:words])


class Corpus:
    def __init__(self, corpus_path=None, edges_path=None):
        corpus_path = corpus_path or os.path.join(DATA_DIR, "corpus.jsonl.gz")
        edges_path = edges_path or os.path.join(DATA_DIR, "edges.jsonl.gz")
        # Public repo ships only a synthetic sample corpus; the full
        # research corpus is not included. Fall back to the sample.
        if not os.path.exists(corpus_path):
            corpus_path = os.path.join(DATA_DIR, "sample_corpus.jsonl")
            edges_path = os.path.join(DATA_DIR, "sample_edges.jsonl")
        self.papers = []
        opener = gzip.open if corpus_path.endswith(".gz") else open
        with opener(corpus_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.papers.append(json.loads(line))
        self.by_id = {p["id"]: p for p in self.papers}
        self.edges = []
        if os.path.exists(edges_path):
            opener = gzip.open if edges_path.endswith(".gz") else open
            with opener(edges_path, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.edges.append(json.loads(line))
        self._build_index()
        self._build_graph()

    def _build_index(self):
        self.doc_tokens, self.doc_tf = [], []
        df = collections.Counter()
        for p in self.papers:
            toks = tokenize(p.get("title", "") + " " + p.get("title", "")
                            + " " + p.get("abstract", ""))
            self.doc_tokens.append(toks)
            self.doc_tf.append(collections.Counter(toks))
            df.update(set(toks))
        n = max(1, len(self.papers))
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5))
                    for t, c in df.items()}
        self.avg_len = (sum(len(t) for t in self.doc_tokens) / n) if n else 1
        self.postings = collections.defaultdict(list)
        for i, toks in enumerate(self.doc_tokens):
            for t in set(toks):
                self.postings[t].append(i)

    def _build_graph(self):
        self.out_edges = collections.defaultdict(list)
        self.in_edges = collections.defaultdict(list)
        for e in self.edges:
            self.out_edges[e["source_id"]].append(e)
            self.in_edges[e["target_id"]].append(e)
        indeg = sorted((len(self.in_edges.get(p["id"], []))
                        for p in self.papers), reverse=True)
        self._indeg_sorted = indeg

    def bm25_candidates(self, title, abstract, top_k=10, year=None,
                        exclude_title=None):
        query = tokenize((title or "") + " " + (title or "") + " "
                         + (abstract or ""))
        qtf = collections.Counter(query)
        scores = collections.defaultdict(float)
        k1, b = 1.5, 0.75
        for term, qcount in qtf.items():
            if term not in self.idf:
                continue
            for i in self.postings.get(term, ()):
                toks = self.doc_tokens[i]
                tf = self.doc_tf[i].get(term, 0)
                denom = tf + k1 * (1 - b + b * len(toks) / self.avg_len)
                scores[i] += self.idf[term] * tf * (k1 + 1) / denom \
                    * (1 + 0.1 * (qcount - 1))
        out = []
        for i, score in sorted(scores.items(), key=lambda kv: -kv[1]):
            p = self.papers[i]
            if exclude_title and p.get("title", "").strip().lower() == \
                    exclude_title.strip().lower():
                continue
            if year and p.get("year") and int(p["year"]) > int(year):
                continue
            out.append({**p, "bm25_score": round(score, 4)})
            if len(out) >= top_k:
                break
        return out

    def position_metrics(self, paper_id=None, placement_edges=None):
        """既存論文なら客観的辺から、新規論文なら配置辺から位置指標を出す。"""
        if paper_id and paper_id in self.by_id:
            indeg = len(self.in_edges.get(paper_id, []))
            outdeg = len(self.out_edges.get(paper_id, []))
            rank = sum(1 for d in self._indeg_sorted if d > indeg) + 1
            return {"paper_id": paper_id, "in_degree": indeg,
                    "out_degree": outdeg,
                    "hub_rank": rank,
                    "hub_percentile": round(
                        100.0 * (1 - rank / max(1, len(self.papers))), 2),
                    "isolation": "isolated" if indeg + outdeg == 0 else
                    ("peripheral" if indeg + outdeg <= 2 else "connected"),
                    "basis": "objective_citation_network"}
        edges = placement_edges or []
        weighted = sum(e.get("weight", 0) for e in edges)
        return {"paper_id": paper_id,
                "placement_edge_count": len(edges),
                "placement_weighted_degree": round(weighted, 3),
                "isolation": "isolated" if not edges else
                ("peripheral" if weighted < 1.0 else "connected"),
                "basis": "predicted_placement_edges"}

    def synergy_proposals(self, placement_edges, exclude_ids=(), top_k=5):
        """配置辺の相手（確実/可能性あり）と共通の隣接を持つ論文を提案する。

        意味: 新規論文が直接は引用していないが、引用先と引用関係を共有する
        論文。ボトルネック解消・補完の候補として提示する（実験的）。
        """
        neighbors = {e["target_id"] for e in placement_edges}
        exclude = set(exclude_ids) | neighbors
        shared = collections.Counter()
        via = collections.defaultdict(set)
        for nid in neighbors:
            adjacent = {e["target_id"] for e in self.out_edges.get(nid, [])}
            adjacent |= {e["source_id"] for e in self.in_edges.get(nid, [])}
            for other in adjacent:
                if other not in exclude and other in self.by_id:
                    shared[other] += 1
                    via[other].add(nid)
        out = []
        for pid, count in shared.most_common(top_k):
            p = self.by_id[pid]
            out.append({
                "schema_version": "1.0.0", "id": pid,
                "title": p.get("title"), "year": p.get("year"),
                "final_evaluation": p.get("final_evaluation"),
                "score": float(count),
                "method": "two_hop_shared_neighbors_experimental",
                "reason": "配置先の論文と共通の引用関係を%d件持つ" % count,
                "shared_neighbors": sorted(via[pid])[:10]})
        return out

    def add_paper(self, paper, edges):
        """生きている評価の入口: 論文と辺を追加し、位置指標を再計算する。
        得点そのものは変えず、ネットワーク位置だけを更新する。"""
        if paper["id"] not in self.by_id:
            self.papers.append(paper)
            self.by_id[paper["id"]] = paper
        for e in edges:
            self.edges.append(e)
            self.out_edges[e["source_id"]].append(e)
            self.in_edges[e["target_id"]].append(e)
        return self.position_metrics(paper["id"])


_CORPUS = None


def get_corpus():
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = Corpus()
    return _CORPUS
