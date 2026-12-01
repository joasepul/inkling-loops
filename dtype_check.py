"""Compare per-parameter dtypes and values: stock from_pretrained (bf16) vs loopmodel.load (packed experts). Needs ~80 GB GPU."""
import torch, json, sys
from transformers import AutoModelForImageTextToText
from loopmodel import load
repo = sys.argv[1] if len(sys.argv) > 1 else "thinkingmachines/Inkling-2-Mini"
ref = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda").eval()
rp = {n.replace("model.language_model.", "model."): p for n, p in ref.named_parameters() if not n.startswith("model.vision") and "multi_modal" not in n}
mine, cfg, _, _ = load(repo)
mp = dict(mine.named_parameters())
bad_dtype, bad_val, missing = [], [], []
for n, p in rp.items():
    if ".mlp.experts." in n: continue
    if n not in mp: missing.append(n); continue
    if mp[n].dtype != p.dtype: bad_dtype.append((n, str(p.dtype), str(mp[n].dtype)))
    elif not torch.equal(mp[n].data, p.data): bad_val.append(n)
# experts: dequantize a few experts and compare to stock dequantized params
ex_err = []
for i in (0, 6, 17, 23):
    E = mine.model.layers[i].mlp.experts; R = ref.model.language_model.layers[i].mlp.experts
    for e in (0, 63, 127):
        ex_err.append((i, e, (E._deq("gu", torch.tensor(e), torch.bfloat16) - R.gate_up_proj[e]).abs().max().item(),
                       (E._deq("dn", torch.tensor(e), torch.bfloat16) - R.down_proj[e]).abs().max().item()))
print(json.dumps({"n_ref_params": len(rp), "missing": missing[:20], "bad_dtype": bad_dtype[:20], "bad_val": bad_val[:20], "expert_maxabs_err": ex_err}, indent=1))
