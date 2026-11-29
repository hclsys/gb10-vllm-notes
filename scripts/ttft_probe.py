import json, sys, time, urllib.request, random
seed, ntok = int(sys.argv[1]), int(sys.argv[2])
random.seed(seed)
words = ['alpha','bravo','charlie','delta','echo','foxtrot','golf','hotel','india','juliet','kilo','lima','mike','november','oscar','papa']
text = 'Summarize this log: ' + ' '.join(random.choice(words) + str(random.randint(0, 999)) for _ in range(ntok // 3))
req = urllib.request.Request('http://127.0.0.1:8976/v1/completions', data=json.dumps({'model': 'm', 'prompt': text, 'max_tokens': 1, 'temperature': 0}).encode(), headers={'Content-Type': 'application/json'})
t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=600)); dt = time.time() - t
print(f'{dt:.2f}s prompt_tokens={r["usage"]["prompt_tokens"]}')
