"""Blog §'Real multi-step benchmarks', 'answers in format' table: count clean short answers in results/samples_<m>.json.
Clean = ends with <|end_message|>, does not start with reasoning ("We need", "The question", "The user", "Let"), < 90 chars.
"""
import json, re
for m in ["orig", "inkblot", "var", "v4a", "v4b"]:
    d = json.load(open(f"results/samples_{m}.json")); n = len(d["items"])
    ok = lambda s: s.endswith("<|end_message|>") and not re.match(r"(We need|The question|The user|Let)", s) and len(s) < 90
    print(m, " ".join(f"K{K}: {sum(map(ok, d['gen'][K]))}/{n}" for K in ["3", "4", "12"]))
