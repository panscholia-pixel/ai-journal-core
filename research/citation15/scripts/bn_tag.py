"""AI-judged bottleneck tagging (open vocabulary, roles) via free NVIDIA NIM chain.
Guards: PaidApiStop (402/cost>0/billing) -> stop everything; QuotaExhausted -> stop; 429 backoff inside chain.
Usage: set -a; . ~/.config/ai-journal/api.env; set +a
       .venv/bin/python scripts/bn_tag.py --ids=data/bn/sample_ids.txt --out=data/bn/tags.jsonl --workers=4 [--limit=N]
Sends ABSTRACT ONLY (no title/venue/authors/year) to limit memorization leakage."""
import sys, os, json, gzip, glob, time, threading, concurrent.futures as cf
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "api_env"))
from ai_journal_api.providers import make_chain, UsageTracker, PaidApiStop, QuotaExhausted

A = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
OUT = A.get("--out", "data/bn/tags.jsonl"); W = int(A.get("--workers", 4)); LIMIT = int(A.get("--limit", 10**9))
MAXTOK = int(A.get("--max_tokens", 16384)); MODE = A.get("--mode", "bn")
CITE_PROMPT = open("zip_extract/website-package-2026-12-12/prompts/citation_prediction.v2-decimal.txt", encoding="utf-8").read()
def field_of(r):
    pt = r.get("primary_topic")
    if isinstance(pt, str):
        import ast
        try: pt = ast.literal_eval(pt)
        except Exception: pt = {}
    return ((pt or {}).get("field") or {}).get("display_name") or "unknown"

PROMPT = """You are a careful research analyst. Read the anonymized abstract below and identify the research BOTTLENECKS it involves.
A bottleneck = a concrete obstacle, limitation, open problem, or barrier that blocks progress in the field (e.g. "slow convergence of MCMC in high dimensions", "lack of labeled training data", "no polynomial-time algorithm for graph isomorphism").
For each bottleneck give:
- "name": a SHORT, GENERIC, field-level name (3-8 English words) that other papers facing the same obstacle would share. Do not use paper-specific names.
- "role": "resolves" if this paper removes or substantially reduces the bottleneck; "has" if the paper suffers from it / leaves it open / only states it as a limitation; "mixed" if partly; "unknown" if unclear.
- "evidence": a verbatim quote from the abstract supporting it.
List 0-4 bottlenecks, most important first. Do not invent bottlenecks the abstract does not support.
Output JSON only: {"bottlenecks": [{"name": "...", "role": "resolves|has|mixed|unknown", "evidence": "..."}]}

Abstract:
"""

def abstract(r):
    if r.get("abstract"): return r["abstract"]
    inv = r.get("abstract_inverted_index") or {}
    pos = [(p, w) for w, ps in inv.items() for p in ps]
    return " ".join(w for _, w in sorted(pos))

def load_rows(ids):
    want, rows = set(ids), {}
    for f in sorted(glob.glob("data/cite15_raw_*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r["id"] in want and r["id"] not in rows:
                    rows[r["id"]] = r
    return rows

def main():
    ids = [l.strip() for l in open(A["--ids"]) if l.strip()]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try: done.add(json.loads(l)["id"])
            except Exception: pass
    ff = OUT.replace(".jsonl", "_fail.txt")
    if os.path.exists(ff): done |= {l.strip() for l in open(ff)}
    todo = [i for i in ids if i not in done][:LIMIT]
    print(f"todo {len(todo)} (done {len(done)})", flush=True)
    rows = load_rows(todo)
    lock = threading.Lock(); tr = UsageTracker()
    orig_res, orig_log = tr.check_and_reserve, tr.log
    tr.check_and_reserve = lambda s: (lock.acquire(), orig_res(s), lock.release())[1]
    tr.log = lambda e: (lock.acquire(), orig_log(e), lock.release())[1]
    stop = threading.Event(); wlock = threading.Lock(); stats = {"ok": 0, "fail": 0, "tok": 0}
    local = threading.local(); pace = threading.Lock(); last = [0.0]
    def work(pid):
        if stop.is_set(): return
        if not hasattr(local, "chain"): local.chain = make_chain(tracker=tr)
        ab = abstract(rows[pid])[:4000]
        with pace:  # client-side pacing: <= 28 call starts/min, below the 35/min guard
            wait = last[0] + 60/28 - time.time()
            if wait > 0: time.sleep(wait)
            last[0] = time.time()
        t = time.time()
        try:
            if MODE == "cite":
                parsed, raw = local.chain.call(CITE_PROMPT.replace("{field}", field_of(rows[pid])).replace("{abstract}", ab).replace("{{", "{").replace("}}", "}"), stage="cite_pred", max_tokens=MAXTOK)
            else:
                parsed, raw = local.chain.call(PROMPT + ab, stage="bn_tag", max_tokens=MAXTOK)
        except PaidApiStop as e:
            stop.set(); print("PAID STOP:", e, flush=True); open("data/bn/PAID_STOP", "w").write(str(e)); return
        except QuotaExhausted as e:
            if "unparsable" in str(e) and "上限" not in str(e) and "429" not in str(e):  # one bad paper, not a quota problem
                with wlock: stats["fail"] += 1
                with open(OUT.replace(".jsonl", "_fail.txt"), "a") as ff: ff.write(pid + "\n")
                print("unparsable, skipped", pid, flush=True); return
            stop.set(); print("QUOTA STOP:", e, flush=True); return
        except Exception as e:
            with wlock: stats["fail"] += 1
            print("fail", pid, str(e)[:200], flush=True); return
        ul = local.chain.usage_log[-1] if local.chain.usage_log else {}
        rec = {"id": pid, "bn": (parsed or {}).get("bottlenecks"), "cite": ({k: (parsed or {}).get(k) for k in ("predicted_citations_15y", "low_estimate", "high_estimate")} if MODE == "cite" else None), "sec": round(time.time() - t, 1),
               "ctok": ul.get("completion_tokens"), "model": ul.get("model")}
        with wlock:
            with open(OUT, "a") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["ok"] += 1; stats["tok"] += rec["ctok"] or 0
            if stats["ok"] % 25 == 0: print(time.strftime("%H:%M:%S"), stats, flush=True)
    with cf.ThreadPoolExecutor(W) as ex: list(ex.map(work, todo))
    print("END", stats, "stopped" if stop.is_set() else "", flush=True)

if __name__ == "__main__":
    main()
