import time, torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
t=time.time()
tok = AutoTokenizer.from_pretrained("allenai/specter2_base")
m = AutoAdapterModel.from_pretrained("allenai/specter2_base")
m.load_adapter("allenai/specter2", source="hf", load_as="proximity", set_active=True)
m.eval(); torch.set_num_threads(4)
print("loaded", round(time.time()-t), "s")
texts = ["Graph neural networks for citation prediction" + tok.sep_token + "We study ... " * 40] * 64
t=time.time()
with torch.inference_mode():
    x = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    e = m(**x).last_hidden_state[:, 0, :]
print(e.shape, round(64/(time.time()-t),1), "docs/s")
