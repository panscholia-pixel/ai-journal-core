"""ストレージ抽象化。既定はSQLite（標準ライブラリ）。

ウェブサイト側は同じ境界（save_submission / get_submission /
list_submissions / save_evaluation / get_evaluation / save_paper /
get_paper / add_edges / neighbors）で自前のDB実装に差し替えられる。
レコードはJSON Schema（schemas/）に適合するdictで受け渡す。
"""
import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_id(prefix):
    return prefix + "-" + uuid.uuid4().hex[:16]


class SqliteStorage:
    def __init__(self, path=None):
        self.path = path or os.environ.get("AI_JOURNAL_DB", "ai_journal.db")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS records "
            "(kind TEXT, id TEXT, status TEXT, body TEXT, "
            "PRIMARY KEY(kind, id))")
        self._conn.commit()

    def _put(self, kind, rid, body, status=None):
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO records VALUES (?,?,?,?)",
                (kind, rid, status, json.dumps(body, ensure_ascii=False)))
            self._conn.commit()
        return body

    def _get(self, kind, rid):
        row = self._conn.execute(
            "SELECT body FROM records WHERE kind=? AND id=?",
            (kind, rid)).fetchone()
        return json.loads(row[0]) if row else None

    def _list(self, kind, status=None):
        if status:
            rows = self._conn.execute(
                "SELECT body FROM records WHERE kind=? AND status=?",
                (kind, status)).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT body FROM records WHERE kind=?", (kind,)).fetchall()
        return [json.loads(r[0]) for r in rows]

    # submissions
    def save_submission(self, sub):
        sub.setdefault("schema_version", "1.0.0")
        sub.setdefault("submission_id", new_id("sub"))
        sub.setdefault("status", "pending")
        sub.setdefault("submitted_at", now_iso())
        return self._put("submission", sub["submission_id"], sub,
                         sub.get("status"))

    def get_submission(self, sid):
        return self._get("submission", sid)

    def list_submissions(self, status=None):
        return self._list("submission", status)

    def set_submission_status(self, sid, status, evaluation_id=None):
        sub = self.get_submission(sid)
        if not sub:
            return None
        sub["status"] = status
        if evaluation_id:
            sub["evaluation_id"] = evaluation_id
        return self.save_submission(sub)

    # evaluations
    def save_evaluation(self, ev):
        ev.setdefault("schema_version", "1.0.0")
        if not ev.get("evaluation_id"):
            ev["evaluation_id"] = new_id("eval")
        return self._put("evaluation", ev["evaluation_id"], ev,
                         ev.get("status"))

    def get_evaluation(self, eid):
        return self._get("evaluation", eid)

    def evaluation_for_submission(self, sid):
        for ev in self._list("evaluation"):
            if ev.get("submission_id") == sid:
                return ev
        return None

    # papers / edges（生きている評価: 追加時に辺と位置指標を更新する入口）
    def save_paper(self, paper):
        paper.setdefault("schema_version", "1.0.0")
        return self._put("paper", paper["id"], paper)

    def get_paper(self, pid):
        return self._get("paper", pid)

    def add_edges(self, edges):
        for e in edges:
            e.setdefault("schema_version", "1.0.0")
            rid = "%s->%s:%s" % (e["source_id"], e["target_id"],
                                 e.get("relation", "cites"))
            self._put("edge", rid, e)
        return edges

    def neighbors(self, pid):
        return [e for e in self._list("edge")
                if e.get("source_id") == pid or e.get("target_id") == pid]


class MemoryStorage(SqliteStorage):
    """テスト用インメモリ実装（同じ境界）。"""
    def __init__(self):
        super().__init__(":memory:")
