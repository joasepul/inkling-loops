import sys, time, torch, torch.nn.functional as F
from datasets import load_dataset
from loopmodel import load, LoopRunner
repo = sys.argv[1] if len(sys.argv) > 1 else "thinkingmachines/Inkling-2-Mini"
t = time.time(); model, cfg, path, missing = load(repo); print("load s", round(time.time() - t), "missing:", missing, flush=True)
print("GPU GB after load", torch.cuda.memory_allocated() / 1e9, flush=True)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(path)
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
ids = tok("\n".join(x for x in ds["text"] if x.strip()), return_tensors="pt").input_ids[0]
x = ids[:1024][None].cuda(); R = LoopRunner(model)
with torch.no_grad():
    for K in (1, 3, 4, 6):
        t = time.time(); lg = R.forward(x, K)[K][0]
        print(f"K={K} nll={F.cross_entropy(lg[:-1], x[0,1:]).item():.4f}  ({time.time()-t:.1f}s)", flush=True)
    out = R.forward(x, 4, readout={1, 2, 3, 4})
    print("readout nlls", {p: round(F.cross_entropy(v[0,:-1], x[0,1:]).item(), 4) for p, v in out.items()}, flush=True)
# training-step memory test: gates trainable, P=8 all readouts
ps = [p for n, p in model.named_parameters() if "_message_gate." in n or "message_input.query" in n]
for p in ps: p.data = p.data.float(); p.requires_grad_(True)
torch.cuda.reset_peak_memory_stats(); t = time.time()
out = R.forward(x, 8, readout=set(range(1, 9)))
loss = sum(F.cross_entropy(v[0, :-1], x[0, 1:]) for v in out.values()); loss.backward()
print(f"train step P=8: {time.time()-t:.1f}s peak GB {torch.cuda.max_memory_allocated()/1e9:.1f}", flush=True)
print("grad norms nonzero:", sum(p.grad is not None and p.grad.abs().sum().item() > 0 for p in ps), "/", len(ps))
