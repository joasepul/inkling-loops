"""Pairwise similarity of end-of-core states across passes (one K=10 forward) and of output
distributions across K (separate forwards). Tests the 'period-3 limit cycle' hypothesis."""
import argparse, json, torch, torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer
from datasets import load_dataset
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
ap.add_argument("--out", default="results/pairwise.json"); ap.add_argument("--P", type=int, default=10); a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
tm = next(m for m in model.modules() if hasattr(m, "message_input")); cfg = tm.config
LS, LE = cfg.loop_layer_index_start, cfg.loop_layer_index_end
S = {"p": 0}; ends = {}; mids = {}
tm.register_forward_pre_hook(lambda m, a_: S.__setitem__("p", 0))
tm.layers[LS].register_forward_pre_hook(lambda m, a_: S.__setitem__("p", S["p"] + 1))
tm.layers[LE - 1].register_forward_hook(lambda m, a_, o: ends.__setitem__(S["p"], (o[0] if isinstance(o, tuple) else o)[0].float()))
tm.layers[LS + 5].register_forward_hook(lambda m, a_, o: mids.__setitem__(S["p"], (o[0] if isinstance(o, tuple) else o)[0].float()))
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
ids = tok("\n".join(t for t in ds["text"] if t.strip()), return_tensors="pt").input_ids[0]
P = a.P; C_end = torch.zeros(P, P); C_mid = torch.zeros(P, P); JS = torch.zeros(P, P); n = 4
for s in range(n):
    x = ids[20000 + s * 512: 20000 + (s + 1) * 512][None].cuda()
    with torch.no_grad():
        cfg.loop_num_passes = P; ends.clear(); mids.clear(); model(input_ids=x, use_cache=False)
        E = torch.stack([F.normalize(ends[p], dim=-1) for p in range(1, P + 1)])
        Mi = torch.stack([F.normalize(mids[p], dim=-1) for p in range(1, P + 1)])
        C_end += torch.einsum("ptd,qtd->pq", E, E).cpu() / E.shape[1] / n
        C_mid += torch.einsum("ptd,qtd->pq", Mi, Mi).cpu() / Mi.shape[1] / n
        lps = []
        for K in range(1, P + 1):
            cfg.loop_num_passes = K; lps.append(F.log_softmax(model(input_ids=x, use_cache=False).logits[0].float(), -1).half())
        for i in range(P):
            for j in range(P):
                pi, pj = lps[i].float(), lps[j].float(); m = torch.logsumexp(torch.stack([pi, pj]), 0) - 0.6931
                JS[i, j] += (0.5 * (pi.exp() * (pi - m)).sum(-1) + 0.5 * (pj.exp() * (pj - m)).sum(-1)).mean().cpu() / n
        del lps
json.dump({"cos_end": C_end.tolist(), "cos_mid": C_mid.tolist(), "js_outputs": JS.tolist()}, open(a.out, "w"))
torch.set_printoptions(precision=2, linewidth=200)
print("cos end-of-core states (pass x pass)\n", C_end); print("cos mid-core (layer 11) states\n", C_mid); print("JS between outputs at K=i and K=j\n", JS)
