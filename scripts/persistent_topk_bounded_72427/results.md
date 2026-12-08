# #72427 bounded radix top-k vs stock persistent_topk on GB10

Setup: `git archive b338d2085f csrc | tar -x -C base`, same for `pr` with 7e9af555cb; copy `binding.cpp` into each with `$d` replaced by `base` / `pr`; `python build.py base`, `python build.py pr` (needs ninja, CUDA_HOME=/usr/local/cuda); then `./drive.sh $PWD`.

GB10 (DGX Spark, sm_121, 48 SMs, smem_optin 101376). base = topk.cu @ b338d2085f, pr = @ 7e9af555cb. Both built as standalone stable-ABI extensions, nvcc 13.0, -gencode sm_121a. x10 calls per CUDA graph, A/B/B/A fresh processes, taskset X925 cores. GPU clock locked to 2000 MHz (thermal). max_seq_len = cols (static graph). 'exact' = index set equals torch.topk; the 4608x96000 False is a tie (exactg.py: every pick >= k-th value, no dups, 0 bad rows).

## main shapes
```
case | rows | vis | cols | k | base A1/A2 us | pr B1/B2 us | speedup | exact
QSA_dec | 3 | 5000 | 139392 | 512 | 136.3/135.4 | 61.9/62.4 | 2.19x | True/True/True/True
QSA_dec | 24 | 5000 | 139392 | 512 | 271.4/270.6 | 65.7/63.7 | 4.19x | True/True/True/True
QSA_dec | 60 | 5000 | 139392 | 512 | 577.6/577.9 | 119.7/120.0 | 4.82x | True/True/True/True
QSA_dec | 128 | 5000 | 139392 | 512 | 1192.2/1193.1 | 180.1/179.4 | 6.64x | True/True/True/True
QSA_dec | 192 | 5000 | 139392 | 512 | 1748.3/1742.2 | 240.2/241.7 | 7.24x | True/True/True/True
QSA_dec | 192 | 24000 | 139392 | 512 | 2971.3/2947.5 | 458.1/472.4 | 6.36x | True/True/True/True
QSA_dec | 384 | 24000 | 139392 | 512 | 6682.9/6641.9 | 1688.3/1727.1 | 3.90x | True/True/True/True
QSA_dec | 3 | 65536 | 139392 | 512 | 371.7/374.5 | 197.3/197.4 | 1.89x | True/True/True/True
QSA_dec | 8 | 96000 | 139392 | 512 | 590.1/584.1 | 219.5/219.5 | 2.67x | True/True/True/True
QSA_dec | 1 | 139392 | 139392 | 512 | 208.9/208.0 | 290.2/289.7 | 0.72x | True/True/True/True
QSA_pre | 512 | 20000 | 139392 | 512 | 8695.5/8683.9 | 2003.6/1976.3 | 4.37x | True/True/True/True
QSA_pre | 4096 | 20000 | 139392 | 512 | 68070.9/68021.8 | 14194.3/13994.1 | 4.83x | True/True/True/True
QSA_pre | 4608 | 96000 | 139392 | 512 | 197538.7/196961.1 | 79269.0/79317.5 | 2.49x | True/False/False/True
DSA_dec | 32 | 32768 | 65536 | 2048 | 501.7/499.3 | 166.2/166.1 | 3.01x | True/True/True/True
DSA_dec | 4 | 65536 | 65536 | 2048 | 196.8/200.8 | 230.8/231.8 | 0.86x | True/True/True/True
DSA_pre | 1024 | 32768 | 65536 | 2048 | 13457.5/13291.4 | 6122.6/6094.5 | 2.19x | True/True/True/True
```

## small-batch / long-context sweep
```
case | rows | vis | cols | k | base A1/A2 us | pr B1/B2 us | speedup | exact
QSA_dec | 1 | 16384 | 139392 | 512 | 122.3/122.8 | 88.2/88.1 | 1.39x | True/True/True/True
QSA_dec | 1 | 32768 | 139392 | 512 | 164.0/164.0 | 118.2/118.2 | 1.39x | True/True/True/True
QSA_dec | 1 | 65536 | 139392 | 512 | 205.1/210.2 | 196.8/196.7 | 1.06x | True/True/True/True
QSA_dec | 1 | 96000 | 139392 | 512 | 205.1/211.2 | 217.2/217.2 | 0.96x | True/True/True/True
QSA_dec | 1 | 139392 | 139392 | 512 | 205.5/205.1 | 291.0/290.9 | 0.71x | True/True/True/True
QSA_dec | 2 | 16384 | 139392 | 512 | 110.9/110.8 | 88.2/88.2 | 1.26x | True/True/True/True
QSA_dec | 2 | 32768 | 139392 | 512 | 146.6/146.7 | 118.8/119.9 | 1.23x | True/True/True/True
QSA_dec | 2 | 65536 | 139392 | 512 | 197.0/197.1 | 197.1/196.8 | 1.00x | True/True/True/True
QSA_dec | 2 | 96000 | 139392 | 512 | 198.6/198.8 | 217.8/217.8 | 0.91x | True/True/True/True
QSA_dec | 2 | 139392 | 139392 | 512 | 198.8/197.0 | 291.4/292.1 | 0.68x | True/True/True/True
QSA_dec | 4 | 16384 | 139392 | 512 | 197.0/196.8 | 88.2/88.5 | 2.23x | True/True/True/True
QSA_dec | 4 | 32768 | 139392 | 512 | 263.1/266.3 | 120.5/121.0 | 2.19x | True/True/True/True
QSA_dec | 4 | 65536 | 139392 | 512 | 373.6/374.9 | 197.6/198.2 | 1.89x | True/True/True/True
QSA_dec | 4 | 96000 | 139392 | 512 | 370.1/368.8 | 219.2/219.0 | 1.69x | True/True/True/True
QSA_dec | 4 | 139392 | 139392 | 512 | 375.2/372.1 | 293.0/293.0 | 1.28x | True/True/True/True
QSA_dec | 8 | 16384 | 139392 | 512 | 284.1/284.0 | 88.2/88.3 | 3.22x | True/True/True/True
QSA_dec | 8 | 32768 | 139392 | 512 | 395.4/393.2 | 121.0/121.0 | 3.26x | True/True/True/True
QSA_dec | 8 | 65536 | 139392 | 512 | 575.3/574.2 | 198.6/198.8 | 2.89x | True/True/True/True
QSA_dec | 8 | 96000 | 139392 | 512 | 579.9/588.5 | 219.4/218.0 | 2.67x | True/True/True/True
QSA_dec | 8 | 139392 | 139392 | 512 | 586.6/582.1 | 296.5/296.1 | 1.97x | True/True/True/True
QSA_dec | 16 | 16384 | 139392 | 512 | 297.9/297.3 | 90.3/90.3 | 3.30x | True/True/True/True
QSA_dec | 16 | 32768 | 139392 | 512 | 411.2/410.9 | 123.1/123.1 | 3.34x | True/True/True/True
QSA_dec | 16 | 65536 | 139392 | 512 | 728.0/730.4 | 200.9/200.9 | 3.63x | True/True/True/True
QSA_dec | 16 | 96000 | 139392 | 512 | 736.3/737.5 | 224.2/224.6 | 3.28x | True/True/True/True
QSA_dec | 16 | 139392 | 139392 | 512 | 754.5/754.1 | 301.8/302.7 | 2.50x | True/True/True/True
DSA_dec | 1 | 32768 | 65536 | 2048 | 194.8/194.4 | 154.7/155.7 | 1.25x | True/True/True/True
DSA_dec | 1 | 65536 | 65536 | 2048 | 205.2/208.6 | 229.5/229.5 | 0.90x | True/True/True/True
DSA_dec | 2 | 32768 | 65536 | 2048 | 179.8/179.1 | 155.7/155.8 | 1.15x | True/True/True/True
DSA_dec | 2 | 65536 | 65536 | 2048 | 197.2/197.6 | 231.5/231.6 | 0.85x | True/True/True/True
DSA_dec | 4 | 32768 | 65536 | 2048 | 180.4/180.5 | 155.8/155.8 | 1.16x | True/True/True/True
DSA_dec | 4 | 65536 | 65536 | 2048 | 200.5/200.6 | 231.8/232.5 | 0.86x | True/True/True/True
DSA_dec | 8 | 32768 | 65536 | 2048 | 335.6/335.8 | 158.6/158.3 | 2.12x | True/True/True/True
DSA_dec | 8 | 65536 | 65536 | 2048 | 415.9/412.1 | 233.0/231.5 | 1.78x | True/True/True/True
DSA_dec | 16 | 32768 | 65536 | 2048 | 339.2/342.2 | 161.8/162.9 | 2.10x | True/True/True/True
DSA_dec | 16 | 65536 | 65536 | 2048 | 540.1/539.6 | 235.0/235.0 | 2.30x | True/True/True/True
```

## guard re-check: base (b338d2085f, main topk unchanged through 590ba965f9) vs PR head 09d5cd3b50 (single-wave guard 5919f45)
Same harness, arm pr2. GPU clock locked to 2000 MHz (thermal).
```
case | rows | vis | cols | k | base A1/A2 us | pr B1/B2 us | speedup | exact
QSA_dec | 1 | 139392 | 139392 | 512 | 209.2/205.1 | 209.7/207.6 | 0.99x | True/True/True/True
QSA_dec | 2 | 139392 | 139392 | 512 | 196.8/195.0 | 198.6/198.0 | 0.99x | True/True/True/True
QSA_dec | 3 | 139392 | 139392 | 512 | 370.3/370.8 | 290.9/292.0 | 1.27x | True/True/True/True
QSA_dec | 4 | 139392 | 139392 | 512 | 373.2/374.5 | 292.9/293.0 | 1.28x | True/True/True/True
QSA_dec | 8 | 139392 | 139392 | 512 | 582.6/584.2 | 295.8/295.5 | 1.97x | True/True/True/True
QSA_dec | 16 | 139392 | 139392 | 512 | 760.5/753.0 | 301.3/302.2 | 2.51x | True/True/True/True
QSA_dec | 1 | 65536 | 139392 | 512 | 205.1/208.1 | 205.1/206.1 | 1.00x | True/True/True/True
QSA_dec | 2 | 65536 | 139392 | 512 | 197.7/198.8 | 197.2/198.5 | 1.00x | True/True/True/True
QSA_dec | 4 | 65536 | 139392 | 512 | 374.7/370.7 | 197.5/196.8 | 1.89x | True/True/True/True
QSA_dec | 6 | 65536 | 139392 | 512 | 392.8/392.0 | 197.8/196.5 | 1.99x | True/True/True/True
QSA_dec | 8 | 65536 | 139392 | 512 | 574.9/575.3 | 198.5/198.3 | 2.90x | True/True/True/True
QSA_dec | 16 | 65536 | 139392 | 512 | 729.9/737.1 | 200.7/200.9 | 3.65x | True/True/True/True
QSA_dec | 1 | 16384 | 139392 | 512 | 122.6/122.2 | 122.4/122.7 | 1.00x | True/True/True/True
QSA_dec | 4 | 16384 | 139392 | 512 | 196.8/196.8 | 88.2/88.2 | 2.23x | True/True/True/True
QSA_dec | 8 | 16384 | 139392 | 512 | 283.4/284.3 | 88.3/88.3 | 3.21x | True/True/True/True
DSA_dec | 1 | 65536 | 65536 | 2048 | 206.1/205.1 | 205.0/208.2 | 1.00x | True/True/True/True
DSA_dec | 2 | 65536 | 65536 | 2048 | 196.8/196.8 | 196.8/196.8 | 1.00x | True/True/True/True
DSA_dec | 4 | 65536 | 65536 | 2048 | 201.0/199.2 | 200.8/200.6 | 1.00x | True/True/True/True
DSA_dec | 6 | 65536 | 65536 | 2048 | 220.8/219.9 | 221.1/220.4 | 1.00x | True/True/True/True
DSA_dec | 8 | 65536 | 65536 | 2048 | 413.5/413.5 | 232.6/232.5 | 1.78x | True/True/True/True
DSA_dec | 16 | 65536 | 65536 | 2048 | 537.2/536.9 | 233.5/234.6 | 2.29x | True/True/True/True
DSA_dec | 4 | 32768 | 65536 | 2048 | 180.5/180.4 | 180.6/180.4 | 1.00x | True/True/True/True
QSA_pre | 512 | 20000 | 139392 | 512 | 8676.1/8650.8 | 1988.0/1968.0 | 4.38x | True/True/True/True
```

## Re-check at head aa7f0df21f (2026-12-08)

- Standalone build: CMake now generates the `bounded_radix_topk_k{512,1024,2048}.cu` TUs from `VLLM_FOR_EACH_BOUNDED_RADIX_TOPK`; generated the same 3 one-line files by hand. Dispatch for contiguous logits is equivalent to 09d5cd3 (stride check moved to the top).
- `bash drive_g3.sh <scratch>` (base b338d20 vs pr3 = aa7f0df), A/B/B/A fresh processes. GPU clock locked to 2000 MHz (thermal).

```
case | rows | vis | cols | k | base A1/A2 us | pr B1/B2 us | speedup | exact
QSA_dec | 1 | 139392 | 139392 | 512 | 206.6/205.1 | 210.3/205.0 | 0.99x | True/True/True/True
QSA_dec | 2 | 139392 | 139392 | 512 | 197.9/198.9 | 198.4/198.7 | 1.00x | True/True/True/True
QSA_dec | 3 | 139392 | 139392 | 512 | 371.7/371.7 | 292.4/292.4 | 1.27x | True/True/True/True
QSA_dec | 4 | 139392 | 139392 | 512 | 374.2/373.6 | 292.9/290.9 | 1.28x | True/True/True/True
QSA_dec | 8 | 139392 | 139392 | 512 | 580.1/585.2 | 295.8/296.0 | 1.97x | True/True/True/True
QSA_dec | 16 | 139392 | 139392 | 512 | 756.8/755.9 | 301.4/302.0 | 2.51x | True/True/True/True
QSA_dec | 1 | 65536 | 139392 | 512 | 205.3/207.3 | 205.1/207.3 | 1.00x | True/True/True/True
QSA_dec | 2 | 65536 | 139392 | 512 | 197.3/196.9 | 197.6/197.6 | 1.00x | True/True/True/True
QSA_dec | 4 | 65536 | 139392 | 512 | 370.8/374.7 | 197.0/196.9 | 1.89x | True/True/True/True
QSA_dec | 6 | 65536 | 139392 | 512 | 392.7/392.9 | 197.3/196.8 | 1.99x | True/True/True/True
QSA_dec | 8 | 65536 | 139392 | 512 | 573.1/578.9 | 198.8/198.6 | 2.90x | True/True/True/True
QSA_dec | 16 | 65536 | 139392 | 512 | 728.3/729.5 | 200.7/200.9 | 3.63x | True/True/True/True
QSA_dec | 1 | 16384 | 139392 | 512 | 122.7/122.8 | 122.8/122.8 | 1.00x | True/True/True/True
QSA_dec | 4 | 16384 | 139392 | 512 | 197.0/196.8 | 88.2/88.2 | 2.23x | True/True/True/True
QSA_dec | 8 | 16384 | 139392 | 512 | 283.6/283.9 | 87.8/88.3 | 3.22x | True/True/True/True
DSA_dec | 1 | 65536 | 65536 | 2048 | 205.5/208.8 | 208.6/205.3 | 1.00x | True/True/True/True
DSA_dec | 2 | 65536 | 65536 | 2048 | 197.1/196.8 | 196.9/196.8 | 1.00x | True/True/True/True
DSA_dec | 4 | 65536 | 65536 | 2048 | 200.0/196.8 | 198.8/200.6 | 0.99x | True/True/True/True
DSA_dec | 6 | 65536 | 65536 | 2048 | 218.8/220.4 | 221.8/221.5 | 0.99x | True/True/True/True
DSA_dec | 8 | 65536 | 65536 | 2048 | 411.6/413.4 | 232.7/232.4 | 1.77x | True/True/True/True
DSA_dec | 16 | 65536 | 65536 | 2048 | 539.1/538.4 | 234.1/234.9 | 2.30x | True/True/True/True
DSA_dec | 4 | 32768 | 65536 | 2048 | 180.5/180.4 | 180.4/180.4 | 1.00x | True/True/True/True
QSA_pre | 512 | 20000 | 139392 | 512 | 8636.0/8641.0 | 1944.0/1984.0 | 4.40x | True/True/True/True
```
