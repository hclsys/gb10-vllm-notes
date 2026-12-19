# FlashInfer GDN prefill: use_cp="auto" on GB10

GB10 is named "NVIDIA GB10", which matches no GDDR marker in `is_gddr_device_host`, so `auto`
uses the HBM threshold (CP when seqs x v-heads < 48 / 2). The fix counts GB10 as non-HBM (< 48 / 3).

flashinfer 0.7.7, torch 2.14.0+cu130, bf16, head dim 128, `backend="flashinfer"`, median of 20-30.
GPU clock locked to 2000 MHz (thermal).

- `auto_pick.py` -> `auto_pick.txt`: forced regular vs forced CP time, and what `auto` picks with the stock and fixed check.
- `cp_chunk.py` -> `cp_chunk.txt`: `auto` time for shapes that keep CP (the check also feeds the CP chunk length), A/B/A/B.
