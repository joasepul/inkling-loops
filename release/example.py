"""Minimal example: run Inkling-2-Mini with this repo's loop adapter at any number of passes K.

    pip install torch transformers huggingface_hub safetensors   (versions as in the research repo's requirements)
    python example.py --K 6 --prompt "If Alice has 3 apples and buys 4 more, how many does she have?"

Needs a GPU with ~32 GB (expert weights stay in the released NVFP4/MXFP8 packing and are dequantized on the fly).
`loopmodel.py` is copied from the research repo; it loads the released base model, adds the LoRA + adapter modules,
and loads `adapter.safetensors` (only the trained parameters, ~240 MB).
"""
import argparse, torch
from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download
from loopmodel import load, load_trained

ap = argparse.ArgumentParser()
ap.add_argument("--K", type=int, default=4, help="loop passes through layers 6-17 (released model: 3)")
ap.add_argument("--prompt", default="What is 17 * 23? Think step by step.")
ap.add_argument("--effort", default="low", help='chat-template reasoning_effort ("none", "low", ...)')
ap.add_argument("--adapter", default="", help="local adapter.safetensors (default: download from this repo)")
ap.add_argument("--repo", default="joseveda/Inkling-2-Mini-Loops")
ap.add_argument("--max_new", type=int, default=512)
a = ap.parse_args()

model, cfg, path, _ = load("thinkingmachines/Inkling-2-Mini")
tok = AutoTokenizer.from_pretrained(path)
load_trained(model, a.adapter or hf_hub_download(a.repo, "adapter.safetensors"))
model.config.loop_num_passes = a.K; model.model.config.loop_num_passes = a.K

text = tok.apply_chat_template([{"role": "user", "content": a.prompt}], tokenize=False, add_generation_prompt=True,
                               reasoning_effort=a.effort)
x = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
with torch.no_grad():
    out = model.generate(input_ids=x, max_new_tokens=a.max_new, do_sample=False)
print(tok.decode(out[0, x.shape[1]:], skip_special_tokens=False))
