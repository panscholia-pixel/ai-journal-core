#!/usr/bin/env python3
"""HTTP API（openapi.yaml と一致。標準ライブラリのみ、認証なし最小例）。

ジャーナル（ウェブサイト）とAIの双方向契約:
  POST /submissions                 投稿を登録（表示情報+内容）
  GET  /submissions?status=pending  AIが未評価投稿を取得
  GET  /submissions/{id}            投稿1件
  POST /evaluations                 {submission_id} または投稿を直接評価
  GET  /evaluations/{id}            評価結果
  GET  /papers/{id}                 コーパス論文
  GET  /papers/{id}/evaluation      その論文の最終評価（あれば）
  GET  /papers/{id}/neighbors       引用関係の隣接辺
  POST /evaluate                    簡易評価（JSON / PDFバイナリ）
  GET  /health

注意: 認証は無い。インターネットに直接公開しないこと。ウェブサイト側で
認証・レート制限・非同期ジョブ化をしてから包むこと（README参照）。
起動: python3 -m ai_journal_core.server --host 127.0.0.1 --port 8765 [--mock]
"""
import argparse
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .config import load_config
from .core import evaluate_paper, evaluate_submission
from .network import get_corpus
from .providers import PaidApiStop, make_provider
from .storage import SqliteStorage

MOCK = False
CONFIG = None
STORAGE = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 30 * 1024 * 1024:
            raise ValueError("body size invalid (max 30MB)")
        return self.rfile.read(length)

    def do_GET(self):
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        q = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        try:
            if parts == ["health"]:
                self._send(200, {"status": "ok", "mock": MOCK,
                                 "corpus_papers": len(get_corpus().papers),
                                 "corpus_edges": len(get_corpus().edges)})
            elif parts == ["submissions"]:
                self._send(200, {"submissions":
                                 STORAGE.list_submissions(q.get("status"))})
            elif len(parts) == 2 and parts[0] == "submissions":
                sub = STORAGE.get_submission(parts[1])
                self._send(200 if sub else 404, sub or {"error": "not found"})
            elif len(parts) == 2 and parts[0] == "evaluations":
                ev = STORAGE.get_evaluation(parts[1])
                self._send(200 if ev else 404, ev or {"error": "not found"})
            elif len(parts) == 2 and parts[0] == "papers":
                paper = get_corpus().by_id.get(parts[1]) or \
                    STORAGE.get_paper(parts[1])
                self._send(200 if paper else 404,
                           paper or {"error": "not found"})
            elif len(parts) == 3 and parts[0] == "papers" and \
                    parts[2] == "evaluation":
                paper = get_corpus().by_id.get(parts[1])
                if not paper:
                    self._send(404, {"error": "not found"})
                else:
                    self._send(200, {
                        "paper_id": parts[1],
                        "final_evaluation": paper.get("final_evaluation"),
                        "note": "15年後引用数予測+α（α=0）。null は未評価。"})
            elif len(parts) == 3 and parts[0] == "papers" and \
                    parts[2] == "neighbors":
                corpus = get_corpus()
                edges = corpus.out_edges.get(parts[1], []) + \
                    corpus.in_edges.get(parts[1], []) + \
                    STORAGE.neighbors(parts[1])
                self._send(200, {"paper_id": parts[1], "edges": edges,
                                 "position_metrics":
                                     corpus.position_metrics(parts[1])})
            else:
                self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(400, {"error": type(e).__name__, "detail": str(e)})

    def do_POST(self):
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        try:
            if parts == ["submissions"]:
                sub = STORAGE.save_submission(
                    json.loads(self._body().decode("utf-8")))
                self._send(201, sub)
            elif parts == ["evaluations"]:
                data = json.loads(self._body().decode("utf-8"))
                if data.get("submission_id"):
                    sub = STORAGE.get_submission(data["submission_id"])
                    if not sub:
                        self._send(404, {"error": "submission not found"})
                        return
                else:
                    sub = STORAGE.save_submission(data)
                STORAGE.set_submission_status(sub["submission_id"],
                                              "evaluating")
                provider = make_provider(CONFIG, mock=MOCK)
                result = evaluate_submission(sub, config=CONFIG,
                                             provider=provider)
                result = STORAGE.save_evaluation(result)
                STORAGE.set_submission_status(
                    sub["submission_id"], result["status"],
                    result["evaluation_id"])
                # 生きている評価: 配置辺を保存し、次回 neighbors に反映
                edges = (result.get("layer3_network") or {}).get(
                    "placement_edges", [])
                for e in edges:
                    e["source_id"] = sub["submission_id"]
                STORAGE.add_edges(edges)
                self._send(201, result)
            elif parts == ["evaluate"]:
                body = self._body()
                ctype = (self.headers.get("Content-Type") or "").lower()
                if "application/pdf" in ctype:
                    q = {k: v[0] for k, v in parse_qs(parsed.query).items()}
                    with tempfile.NamedTemporaryFile(suffix=".pdf",
                                                     delete=False) as f:
                        f.write(body)
                        tmp = f.name
                    try:
                        result = evaluate_paper(
                            pdf_path=tmp, title=q.get("title"),
                            field=q.get("field"),
                            year=int(q["year"]) if q.get("year") else None,
                            category=q.get("category", "preprint"),
                            mock=MOCK, config=CONFIG)
                    finally:
                        os.unlink(tmp)
                else:
                    data = json.loads(body.decode("utf-8"))
                    result = evaluate_paper(
                        title=data.get("title"),
                        abstract=data.get("abstract"),
                        full_text=data.get("full_text"),
                        field=data.get("field"), year=data.get("year"),
                        category=data.get("category", "preprint"),
                        mock=MOCK, config=CONFIG)
                self._send(200, result)
            else:
                self._send(404, {"error": "not found"})
        except PaidApiStop as e:
            self._send(503, {"error": "paid_api_stop", "detail": str(e)})
        except Exception as e:
            self._send(400, {"error": type(e).__name__, "detail": str(e)})


def main():
    global MOCK, CONFIG, STORAGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--db", default=None, help="SQLiteファイル（既定 ai_journal.db）")
    args = ap.parse_args()
    MOCK = args.mock
    CONFIG = load_config()
    STORAGE = SqliteStorage(args.db)
    corpus = get_corpus()
    print("corpus papers:", len(corpus.papers), "edges:", len(corpus.edges),
          "mock:", MOCK)
    print("listening on http://%s:%d" % (args.host, args.port))
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
