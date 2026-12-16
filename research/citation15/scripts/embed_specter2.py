"""Embed title+abstract of all cite15 papers with SPECTER2 (base + proximity adapter), CPU, resumable.
Output: data/specter2_emb.npy (float16 rows aligned with data/specter2_ids.json)."""
import glob, gzip, json, os, sys, time
import numpy as np, torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

MAXLEN = int(os.environ.get("MAXLEN", 192)); BS = 32
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
NEW = os.environ.get("NEW")  # e.g. NEW="data/pending/*.jsonl.gz": embed only ids missing from specter2_ids.json, then append
ids, texts, seen = [], [], set(json.load(open("data/specter2_ids.json"))) if NEW else set()
for fn in sorted(glob.glob(NEW or "data/cite15_raw_*.jsonl.gz")):
    for l in gzip.open(fn, "rt"):
        w = json.loads(l)
        if w["id"] in seen or not w.get("abstract"): continue
        seen.add(w["id"]); ids.append(w["id"]); texts.append((w.get("title") or "", w["abstract"]))
order = sorted(range(len(ids)), key=lambda i: ids[i]); ids = [ids[i] for i in order]; texts = [texts[i] for i in order]
tok = AutoTokenizer.from_pretrained("allenai/specter2_base")
m = AutoAdapterModel.from_pretrained("allenai/specter2_base")
m.load_adapter("allenai/specter2", source="hf", load_as="proximity", set_active=True)
m.set_active_adapters("proximity"); m.eval()
if os.environ.get("QUANT", "1") == "1":
    m = torch.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
CD = "data/emb_chunks_new" if NEW else "data/emb_chunks"
os.makedirs(CD, exist_ok=True)
CH = 2048; t0 = time.time(); done = 0
for c0 in range(0, len(ids), CH):
    fn = f"{CD}/{c0:07d}.npy"
    if os.path.exists(fn): continue
    out = []
    # sort chunk by length to reduce padding
    chunk = list(range(c0, min(c0 + CH, len(ids))))
    chunk_sorted = sorted(chunk, key=lambda i: len(texts[i][1]))
    embs = {}
    with torch.inference_mode():
        for b in range(0, len(chunk_sorted), BS):
            bi = chunk_sorted[b:b + BS]
            x = tok([texts[i][0] + tok.sep_token + texts[i][1] for i in bi], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
            e = m(**x).last_hidden_state[:, 0, :].numpy()
            for i, v in zip(bi, e): embs[i] = v
    np.save(fn, np.stack([embs[i] for i in chunk]).astype(np.float16))
    done += len(chunk)
    print(f"{c0 + len(chunk)}/{len(ids)}  {done / (time.time() - t0):.1f} docs/s", flush=True)
E = np.concatenate([np.load(f"{CD}/{c0:07d}.npy") for c0 in range(0, len(ids), CH)])
if NEW:
    E = np.concatenate([np.load("data/specter2_emb.npy"), E]); ids = json.load(open("data/specter2_ids.json")) + ids
np.save("data/specter2_emb.npy", E); json.dump(ids, open("data/specter2_ids.json", "w"))
print("saved", E.shape)
