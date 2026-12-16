"""SPECTER2 embeddings for the placement corpus (network nodes + old-package arXiv distractors + aux citers). Resumable.
Output: data/place_emb.npy (float16) + data/place_ids.json."""
import glob, gzip, json, os, time
import numpy as np, torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
torch.set_num_threads(int(os.environ.get("THREADS", 3))); MAXLEN = 128; BS = 32; CH = 2048
docs = {}
for l in gzip.open("data/corpus_oa.jsonl.gz", "rt"):
    d = json.loads(l); docs[d["id"]] = (d.get("title") or "", d.get("abstract") or "")
for l in gzip.open("zip_extract/website-package-2026-12-12/data/corpus.jsonl.gz", "rt"):
    d = json.loads(l); docs.setdefault(d["id"], (d.get("title") or "", d.get("abstract") or ""))
for fn in sorted(glob.glob("data/citers_p*.jsonl.gz")):
    for l in gzip.open(fn, "rt"):
        d = json.loads(l); docs.setdefault(d["id"], (d.get("title") or "", d.get("abstract") or ""))
ids = sorted(docs); texts = [docs[i] for i in ids]; print("docs", len(ids), flush=True)
tok = AutoTokenizer.from_pretrained("allenai/specter2_base")
m = AutoAdapterModel.from_pretrained("allenai/specter2_base")
m.load_adapter("allenai/specter2", source="hf", load_as="proximity", set_active=True); m.set_active_adapters("proximity"); m.eval()
os.makedirs("data/place_chunks", exist_ok=True); t0 = time.time(); done = 0
for c0 in range(0, len(ids), CH):
    fn = f"data/place_chunks/{c0:07d}.npy"
    if os.path.exists(fn): continue
    chunk = list(range(c0, min(c0 + CH, len(ids)))); cs = sorted(chunk, key=lambda i: len(texts[i][1])); embs = {}
    with torch.inference_mode():
        for b in range(0, len(cs), BS):
            bi = cs[b:b + BS]
            x = tok([texts[i][0] + tok.sep_token + texts[i][1] for i in bi], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
            for i, v in zip(bi, m(**x).last_hidden_state[:, 0, :].numpy()): embs[i] = v
    np.save(fn, np.stack([embs[i] for i in chunk]).astype(np.float16)); done += len(chunk)
    print(f"{c0 + len(chunk)}/{len(ids)}  {done / (time.time() - t0):.1f} docs/s", flush=True)
E = np.concatenate([np.load(f"data/place_chunks/{c0:07d}.npy") for c0 in range(0, len(ids), CH)])
np.save("data/place_emb.npy", E); json.dump(ids, open("data/place_ids.json", "w")); print("saved", E.shape, flush=True)
