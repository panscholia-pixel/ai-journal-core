"""Column-projected range reads of the free OpenAlex quarterly snapshot (Parquet, CC0, anonymous HTTPS on S3). No API budget used.
For every work that is (publication_year <= 2011) or one of our cite15 papers, keep: id(int), year, source(int), authors(list<int>, in author order).
One output shard per source file, written atomically (tmp + rename) so the run is resumable and never appends.
Stops everything on 401/402/403 (access or billing change). Provenance: data/provenance/openalex_snapshot.jsonl
Usage: .venv/bin/python scripts/fetch_snapshot_authors.py [--threads=4] [--limit=N]"""
import sys, os, json, time, glob, gzip, threading, fcntl
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
A = dict(a[2:].split("=", 1) for a in sys.argv[1:] if "=" in a)
OUT = "data/snapshot/authors"; PROV = "data/provenance/openalex_snapshot.jsonl"
os.makedirs(OUT, exist_ok=True); os.makedirs("data/provenance", exist_ok=True)
lockf = open("data/snapshot/.lock_authors", "w"); fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)  # single writer
pa.set_cpu_count(2)
stop = threading.Event(); plock = threading.Lock(); tl = threading.local(); stat = dict(bytes=0, reqs=0, rows=0, kept=0, files=0)
t0 = time.time()

class Fatal(Exception): pass
class S3File:
    """Minimal read-only seekable file over HTTP range requests."""
    def __init__(s, url, size): s.url, s.size, s.pos, s.closed = url, size, 0, False
    def seek(s, o, w=0): s.pos = o if w == 0 else (s.pos + o if w == 1 else s.size + o); return s.pos
    def tell(s): return s.pos
    def readable(s): return True
    def seekable(s): return True
    def writable(s): return False
    def flush(s): pass
    def close(s): s.closed = True
    def read(s, n=-1):
        if n is None or n < 0: n = s.size - s.pos
        n = min(n, s.size - s.pos)
        if n <= 0: return b""
        if not hasattr(tl, "s"): tl.s = requests.Session()
        for k in range(7):
            if stop.is_set(): raise Fatal("stopped")
            try:
                r = tl.s.get(s.url, headers={"Range": f"bytes={s.pos}-{s.pos+n-1}", "User-Agent": "citation-research/0.1"}, timeout=120)
                if r.status_code in (401, 402, 403): stop.set(); raise Fatal(f"HTTP {r.status_code} {s.url}")
                if r.status_code == 206 and len(r.content) == n:
                    s.pos += n
                    with plock: stat["bytes"] += n; stat["reqs"] += 1
                    return r.content
            except requests.RequestException: pass
            time.sleep(min(60, 2 ** k))
        raise IOError(f"gave up on {s.url}")

tf = "data/snapshot/targets.json"
if not os.path.exists(tf): json.dump(sorted({int(json.loads(l)["id"].rsplit("/W", 1)[1]) for fn in glob.glob("data/cite15_raw_*.jsonl.gz") + glob.glob("data/cite15_old_*.jsonl.gz") for l in gzip.open(fn, "rt")}), open(tf, "w"))
targets = json.load(open(tf))
targets = pa.array(targets, pa.int64()); print("targets", len(targets), f"{time.time()-t0:.0f}s", flush=True)
def toint(a): return pc.cast(pc.replace_substring(a, "https://openalex.org/W", ""), pa.int64())

def lid(a, p): return pc.cast(pc.replace_substring(a, "https://openalex.org/" + p, ""), pa.int64())
def one(i, e):
    """Same row filter and order as fetch_snapshot_refs.py, so shard i here is row-aligned with data/snapshot/pre2012/i."""
    out = f"{OUT}/{i:05d}.parquet"
    if os.path.exists(out) or stop.is_set(): return
    url = e["url"].replace("s3://openalex/", "https://openalex.s3.amazonaws.com/"); parts = []; rows = 0
    f = pq.ParquetFile(S3File(url, e["meta"]["content_length"]), pre_buffer=True)
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["id", "publication_year", "authorships.list.element.author.id", "primary_location.source.id"], use_threads=False)
        rows += len(t); ids = toint(t["id"])
        m = pc.or_(pc.fill_null(pc.less_equal(t["publication_year"], 2011), False), pc.is_in(ids, value_set=targets))
        t = t.filter(m).combine_chunks(); ids = ids.filter(m)
        if not len(t): continue
        c = t["authorships"].chunk(0); n = pc.fill_null(pc.list_value_length(c), 0).to_numpy(zero_copy_only=False); off = np.r_[0, np.cumsum(n)].astype(np.int32)
        au = pc.fill_null(lid(pc.struct_field(pc.struct_field(c.flatten(), "author"), "id"), "A"), 0)  # 0 = author without an id; position is kept
        assert len(au) == off[-1]
        so = pc.fill_null(lid(pc.struct_field(pc.struct_field(t["primary_location"].chunk(0), "source"), "id"), "S"), 0)
        parts.append(pa.table({"id": ids, "year": pc.cast(t["publication_year"], pa.int16()), "source": so, "authors": pa.ListArray.from_arrays(pa.array(off), au)}))
    T = pa.concat_tables(parts) if parts else pa.table({"id": pa.array([], pa.int64()), "year": pa.array([], pa.int16()), "source": pa.array([], pa.int64()), "authors": pa.array([], pa.list_(pa.int64()))})
    assert rows == e["meta"]["record_count"], (rows, e); ref = pq.read_table(f"data/snapshot/pre2012/{i:05d}.parquet", columns=["id"]); assert T["id"].to_pylist() == ref["id"].to_pylist(), ("misaligned", i)
    pq.write_table(T, out + ".tmp", compression="zstd"); os.replace(out + ".tmp", out)
    with plock:
        stat["files"] += 1; stat["rows"] += rows; stat["kept"] += len(T)
        open(PROV, "a").write(json.dumps({"source": "openalex_snapshot", "release": "2026-10-14", "license": "CC0-1.0", "columns": "author ids, source id", "url": url, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rows": rows, "kept": len(T), "shard": out, "cost_usd": 0}) + "\n")
        if stat["files"] % 20 == 0: print(f"[{time.time()-t0:.0f}s]", {**stat, "GB": round(stat["bytes"] / 1e9, 2)}, flush=True)

E = json.load(open("data/snapshot/manifest_works.json"))["files"]
order = sorted(range(len(E)), key=lambda i: -E[i]["meta"]["content_length"])
if "limit" in A: order = order[-900:][:int(A["limit"])]
bad = []
def safe(i):
    try: one(i, E[i])
    except Exception as x: bad.append(i); print("FAIL", i, repr(x)[:300], flush=True)
with ThreadPoolExecutor(int(A.get("threads", 4))) as ex: list(ex.map(safe, order))
print("DONE", stat, "failed", len(bad), "stopped", stop.is_set(), f"{time.time()-t0:.0f}s", flush=True)
sys.exit(1 if bad else 0)
