"""Text-only prefix-cache drift check for #70266. Each prompt is sent twice, one at a time, temperature 0.
Second send can hit the prefix cache. Logs prompt/cached tokens, step-0 logprob, greedy text.
    python prefix_cache_drift.py <url ending in /v1> <key file> <out.jsonl>"""
import json, sys, urllib.request
URL, KEY, OUT = sys.argv[1].rstrip("/"), open(sys.argv[2]).read().strip(), sys.argv[3]
BASE = ("A small town keeps its water in a tower on the hill. Every morning the pump fills it, and every evening the houses drain it. "
        "In summer the evening drain is bigger, so the pump runs longer, and the old motor gets hot. ")
PROMPTS = {f"x{n}": f"Case {n}. " + (BASE * n) + "Explain in four sentences what the town should change first, and why." for n in (0, 1, 2, 4, 6)}
def ask(text):
    body = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 64,
            "logprobs": True, "top_logprobs": 1}
    r = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    j = json.load(urllib.request.urlopen(r, timeout=600))
    c, u = j["choices"][0], j["usage"]
    lp = [t["logprob"] for t in c["logprobs"]["content"]]
    return {"prompt_tokens": u["prompt_tokens"], "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "lp0": lp[0], "lp": lp, "text": c["message"]["content"]}
with open(OUT, "w") as f:
    for name, text in PROMPTS.items():
        for p in (1, 2):
            o = ask(text); o.update(name=name, send=p); f.write(json.dumps(o) + "\n")
            print(name, p, o["prompt_tokens"], o["cached"], round(o["lp0"], 4), flush=True)
