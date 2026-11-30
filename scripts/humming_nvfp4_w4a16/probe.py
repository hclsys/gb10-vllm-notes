# Marlin vs Humming probe against a running server: prefill ms (max_tokens=1, median of 5) and decode tok/s (bs 1 / 8, 256 tokens, median of 5).
import json, statistics, sys, time, random, concurrent.futures as cf, urllib.request
URL = "http://127.0.0.1:8993/v1/completions"
def post(ids, max_tokens):
    body = json.dumps({"model": "m", "prompt": ids, "max_tokens": max_tokens, "temperature": 0, "ignore_eos": True}).encode()
    t0 = time.perf_counter()
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=600))
    return time.perf_counter() - t0, r["usage"]["completion_tokens"]
rng = random.Random(0)
def ids(n): return [rng.randrange(1000, 30000) for _ in range(n)]
post(ids(64), 8)  # warm
out = {}
for n in (512, 2048):
    ts = [post(ids(n), 1)[0] * 1000 for _ in range(5)]
    out[f"prefill {n} ms"] = round(statistics.median(ts), 1)
for bs in (1, 8):
    rates = []
    for _ in range(5):
        prompts = [ids(128) for _ in range(bs)]
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(bs) as ex:
            res = list(ex.map(lambda p: post(p, 256), prompts))
        rates.append(sum(c for _, c in res) / (time.perf_counter() - t0))
    out[f"decode bs={bs} tok/s"] = round(statistics.median(rates), 1)
print(json.dumps(out), flush=True)
