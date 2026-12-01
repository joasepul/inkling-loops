"""E1: inference-only fixes for K>3, no training. Message damping: the message source handed to pass p+1 is
a*source_{p-1} + (1-a)*source_p (see LoopRunner.forward). a=0 is the original model. Same 12 eval seqs as probe.py."""
import json, math, sys, torch, torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer
from loopmodel import load, LoopRunner
repo = sys.argv[1] if len(sys.argv) > 1 else "thinkingmachines/Inkling-2-Mini"
out_path = sys.argv[2] if len(sys.argv) > 2 else "results/e1_damp.json"
model, cfg, path, _ = load(repo); tok = AutoTokenizer.from_pretrained(path); R = LoopRunner(model)
te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
ids = tok("\n".join(t for t in te["text"] if t.strip()), return_tensors="pt").input_ids[0]
seqs = [ids[i * 1024:(i + 1) * 1024] for i in range(12)]
Ks = list(range(1, 11)); res = {}
with torch.no_grad():
    for a in (None, 0.25, 0.5, 0.75):
        nll = {K: [] for K in Ks}
        for x in seqs:
            x = x[None].cuda(); y = x[0, 1:]
            out = R.forward(x, 10, readout=set(Ks), damp=a, readout_fn=lambda lg: F.cross_entropy(lg[0, :-1], y).item())
            for K in Ks: nll[K].append(out[K])
        res[str(a)] = {K: math.exp(sum(v) / len(v)) for K, v in nll.items()}
        print("damp", a, {K: round(v, 3) for K, v in res[str(a)].items()}, flush=True)
json.dump(res, open(out_path, "w"), indent=1)
