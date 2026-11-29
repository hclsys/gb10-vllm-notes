import asyncio, random, sys, time, aiohttp
N, C = int(sys.argv[1]), int(sys.argv[2])
async def one(s, sem, stats):
    async with sem:
        body = {"model": "bge-m3", "input": [random.randrange(1000, 100000) for _ in range(8192)]}
        try:
            async with s.post("http://127.0.0.1:8990/v1/embeddings", json=body) as r:
                await r.read(); stats[r.status] = stats.get(r.status, 0) + 1
        except Exception as e:
            stats["exc"] = stats.get("exc", 0) + 1
async def main():
    random.seed(0); sem = asyncio.Semaphore(C); stats = {}; t0 = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        await asyncio.gather(*[one(s, sem, stats) for _ in range(N)])
    print("emb", stats, round(time.time() - t0, 1), "s")
asyncio.run(main())
