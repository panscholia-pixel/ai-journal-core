import time, torch, glob, gzip, json
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
torch.set_num_threads(4)
texts=[]
for l in gzip.open(sorted(glob.glob("data/cite15_raw_*.jsonl.gz"))[0],"rt"):
    w=json.loads(l); texts.append((w.get("title") or "")+" [SEP] "+w["abstract"])
    if len(texts)>=96: break
tok=AutoTokenizer.from_pretrained("allenai/specter2_base")
base=AutoAdapterModel.from_pretrained("allenai/specter2_base"); base.load_adapter("allenai/specter2",source="hf",load_as="p",set_active=True); base.eval()
q=torch.quantization.quantize_dynamic(base,{torch.nn.Linear},dtype=torch.qint8)
for name,m in (("fp32",base),("int8",q)):
    for L in (128,256):
        t=time.time()
        with torch.inference_mode():
            for b in range(0,96,32):
                x=tok(texts[b:b+32],padding=True,truncation=True,max_length=L,return_tensors="pt"); m(**x)
        print(name,L,round(96/(time.time()-t),1),"docs/s",flush=True)
