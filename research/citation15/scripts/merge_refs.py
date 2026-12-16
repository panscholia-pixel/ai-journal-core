"""Merge reference lists of all cite15 papers from every source; collapse records that share a DOI; count time-safe citations.
Out: data/refs_merged.npz (ids, ptr, ref, ref-level year and cumulative citations by citing year, coverage per source). --no_s2 drops Semantic Scholar."""
import sys, glob, gzip, json, numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc, time
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:.0f}s]", *x, flush=True)
num = lambda s: int(s.rsplit("/W", 1)[1])
P = sorted({num(json.loads(l)["id"]) for fn in glob.glob("data/cite15_raw_*.jsonl.gz") for l in gzip.open(fn, "rt")})
P = np.array(P); pset = pa.array(P); R = {int(p): set() for p in P}; cov = {}
shards = sorted(glob.glob("data/snapshot/pre2012/*.parquet")); log("papers", len(P), "shards", len(shards))
for s in shards:
    m = pq.read_table(s, columns=["id", "refs"]); m = m.filter(pc.is_in(m["id"], value_set=pset))
    for i, r in zip(m["id"].to_pylist(), m["refs"].to_pylist()):
        if r: R[i].update(r)
cov["openalex_snapshot"] = sum(bool(v) for v in R.values())
n0 = {p for p in R if R[p]}
for fn in glob.glob("data/refs_salvaged.jsonl.gz") + glob.glob("data/refs_part_*.jsonl.gz"):
    try:
        for l in gzip.open(fn, "rt"):
            w = json.loads(l); i = num(w["id"])
            if i in R: R[i].update(num(x) for x in w["refs"])
    except EOFError: pass
cov["+openalex_api"] = sum(bool(v) for v in R.values())
# gap sources: references identified by DOI / MAG id
G = {}
for fn in sorted(glob.glob("data/gap/*_*.jsonl.gz")):
    if "--no_s2" in sys.argv and "/s2_" in fn: continue
    try:
        for l in gzip.open(fn, "rt"):
            w = json.loads(l)
            if w["refs"]: G.setdefault(w["source"], {})[num(w["id"])] = w["refs"]
    except EOFError: pass
want = {(z.get("doi") or z.get("DOI") or "").lower() for d in G.values() for r in d.values() for z in r} - {""}
wa = pa.array(sorted("https://doi.org/" + x for x in want), pa.string())
# duplicates: every DOI that occurs on our references is mapped to its smallest OpenAlex id
refu = np.unique(np.fromiter((x for v in R.values() for x in v), np.int64)); rua = pa.array(refu); d2i = {}; i2d = {}
for s in shards:
    t = pq.read_table(s, columns=["id", "doi"]); t = t.filter(pc.is_valid(t["doi"])); dl = pc.utf8_lower(t["doi"])
    m = pc.or_(pc.is_in(dl, value_set=wa), pc.is_in(t["id"], value_set=rua)) if len(wa) else pc.is_in(t["id"], value_set=rua)
    for i, d in zip(t["id"].filter(m).to_pylist(), dl.filter(m).to_pylist()): d2i[d] = min(i, d2i.get(d, i)); i2d[i] = d
log("doi map", len(d2i))
for src, d in G.items():
    hit = 0
    for p, rs in d.items():
        for z in rs:
            x = z.get("openalex"); i = int(x.strip("W")) if x else None
            if i is None: i = d2i.get("https://doi.org/" + (z.get("doi") or z.get("DOI") or "").lower())
            if i is None and z.get("MAG"): i = int(z["MAG"])
            if i and p in R: R[p].add(i); hit += 1
    cov["+" + src] = sum(bool(v) for v in R.values()); log(src, "papers", len(d), "refs mapped", hit)
for p in R: R[p] = {d2i.get(i2d.get(x), x) if x in i2d else x for x in R[p]} - {p}
log("coverage (papers with refs, cumulative)", {k: (v, round(v / len(P), 4)) for k, v in cov.items()})
ptr = np.r_[0, np.cumsum([len(R[int(p)]) for p in P])]; ref = np.fromiter((x for p in P for x in sorted(R[int(p)])), np.int64, ptr[-1])
U = np.unique(ref); log("refs", len(ref), "unique", len(U))
uy = np.zeros(len(U), np.int16)
# citations per reference by citing year: column 0 = <=1999, then 2000..2011. alt ids of the same DOI count for the canonical id
alt = [(i, d2i[d]) for i, d in i2d.items() if d2i[d] != i]; K = np.r_[U, np.array([a for a, _ in alt], np.int64)]; V = np.r_[U, np.array([b for _, b in alt], np.int64)]
K, k1 = np.unique(K, return_index=True); V = np.searchsorted(U, V[k1]); V = np.minimum(V, len(U) - 1)
C = np.zeros((len(U), 13), np.int32)
for n, s in enumerate(shards):
    t = pq.read_table(s, columns=["id", "year", "refs"]); yy = pc.fill_null(t["year"], 0).to_numpy(); i_ = t["id"].to_numpy(); a = np.minimum(np.searchsorted(U, i_), len(U) - 1); ok = U[a] == i_; uy[a[ok]] = yy[ok]; c = t["refs"].combine_chunks(); c = c.chunk(0) if isinstance(c, pa.ChunkedArray) else c
    v = c.flatten().to_numpy(zero_copy_only=False); y = np.repeat(yy, pc.fill_null(pc.list_value_length(c), 0).to_numpy(zero_copy_only=False))
    a = np.minimum(np.searchsorted(K, v), len(K) - 1); ok = (K[a] == v) & (y <= 2011) & (y > 0)
    np.add.at(C, (V[a[ok]], np.clip(y[ok] - 1999, 0, 12)), 1)
    if n % 300 == 0: log("citations", n)
np.savez_compressed("data/refs_merged.npz", ids=P, ptr=ptr, ref=ref, U=U, uyear=uy, cites=C); json.dump({"papers": len(P), "cumulative_with_refs": cov, "shards": len(shards), "time": time.strftime("%F %T")}, open("data/refs_merged.json", "w"))
log("saved")
