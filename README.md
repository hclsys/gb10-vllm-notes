# gb10-vllm-notes

vLLM on GB10 (DGX Spark: sm_121, aarch64, CUDA 13, 128 GB unified memory).

When an open vLLM PR touches SM12x code, I run it on this box and post the numbers on the PR.
This repo keeps the scripts and the results in one place.

Since 2026-11-27 the box runs with CPU and GPU clock caps (GPU locked to 2000 MHz) because of the
DGX Spark hard power-off problem, see [thermal/](thermal/). Perf numbers after that date are with
caps on.

## Recent GB10 results

| PR / issue | What | On GB10 |
|---|---|---|
| [#79716](https://github.com/vllm-project/vllm/pull/79716#issuecomment-8311616970) | Sleep instead of spin while waiting for D2H copies (PyTorch < 2.16) | Engine CPU 104% -> 43-46%, TTFT +0.5 ms, ITL median same. Scripts: `scripts/d2h_wait_79716/` |
| [#79577](https://github.com/vllm-project/vllm/issues/79577#issuecomment-8311643016) | Linux background memory compaction slows the GPU | One Spark too: 4096 matmul 1.6 -> 2.0-2.5 ms during a pass. With 16 GiB pinned it repeats every 33 s. No served model yet. Scripts: `scripts/pinned_compaction_79460/` |
| [#77813](https://github.com/vllm-project/vllm/pull/77813#issuecomment-8285861356) | Grouped MXFP8 BMM (DeepSeek V4 `wo_a`): emulation -> b12x | 1.49x to 1.96x over T 1..2048, no slower case. Kernel level only. Script: `scripts/b12x_wo_a_bmm_77813/` |
| [#78304](https://github.com/vllm-project/vllm/pull/78304#issuecomment-8285862187) | XQA decode without cubins or network | Builds in ~9 s, 0 HTTP tries, max err 0.002. Main turns it off offline. Script: `scripts/xqa_offline_78304/` |
| [#77357](https://github.com/vllm-project/vllm/pull/77357#issuecomment-8259898844) | Inkling 2 NVFP4 MoE: launch order swap in `_expert_gemm` | Mini layer on main: 1.02x at M 1, 1.64x at 2048, 1.85x at 4096, 1.61x at 8192. Stacks with the PR's tiling. Bit-identical. Script: `scripts/inkling2_launch_order_77357/` |
| [#78889](https://github.com/vllm-project/vllm/pull/78889#issuecomment-8259899221) | FlashInfer JIT job cap | 8 jobs x ~6 GiB per cicc is ~48 GiB; unset went to 17 at once. Total memory at import misses the weights on unified memory |
| [#79050](https://github.com/vllm-project/vllm/pull/79050#issuecomment-8227745808) | NVFP4 KV cache decode on SM12x: XQA -> FA2 | n-gram spec decode crashes with the PR (2 of 2), one gate fixes it. No spec: 16K x 8 30.8 -> 25.6 ms per step, 4K x 32 5% slower. Script: `scripts/nvfp4_spec_79050/` |
| [flashinfer#11558](https://github.com/flashinfer-ai/flashinfer/pull/11558#issuecomment-8227746703) | GDN chunk-parallel prefill: host time per call | 126-127 -> 72-73 us (non-CP ~51 us), 103-109 us when the prompt length is new. 252 tests pass. Script: `scripts/gdn_cp_host_time_fi11558/` |
| [DeepGEMM#96](https://github.com/vllm-project/DeepGEMM/pull/96#issuecomment-8192622780) | Two-sweep indexer scheduler | 16-64 requests at 32K about 1.8x, 24 requests flat, 8 x 32K 5% slower. Logits bitwise equal. Script: `scripts/dg_two_sweeps_96/` |
| [#68082](https://github.com/vllm-project/vllm/pull/68082#issuecomment-8192623225) | b12x FC2 input scale kept out of the quant config | 51 tests pass with the fix, 3 fail with main's experts file |
| [#78359](https://github.com/vllm-project/vllm/pull/78359#issuecomment-8157258519) | Batch-invariant FP8 / NVFP4 tiles on SM120 | FP8 M>256: 128x128 is 9-38% faster in 17 of 18 cells the PR's cutoff leaves on 64x64. NVFP4 at M<=16 1.75-1.97x. Bitwise equal. Script: `scripts/bi_tiles_78359/` |
| [#78318](https://github.com/vllm-project/vllm/pull/78318#issuecomment-8157257861) | Mistral 5 indexer scores 16 heads, not 32 | gate was exact sm_120, now covers GB10. Scoring call 26-45% faster, [indexer step in the engine](https://github.com/vllm-project/vllm/pull/78318#issuecomment-8181549581) 23-24% at 64K-128K prompts (4-layer cut-down). Script: `scripts/mistral5_idx16_78318/` |
| [bnb-plugin#14](https://github.com/vllm-project/vllm-bnb-plugin/pull/14#issuecomment-8125290292) | FP4 MoE experts loaded as NF4 | Tiny Qwen3-MoE vs the same weights in fp16: fp4 0/64 tokens match on main, 64/64 with the PR. nf4 64/64 on both. Script: `scripts/bnb_moe_fp4_e2e/` |
| [#77091](https://github.com/vllm-project/vllm/pull/77091#issuecomment-8125290596) | Wave-aware tiles for FP8 CUTLASS GEMMs on SM120 | M<=16 1-4% faster in nearly every cell, 4096x12288 -35% at M=8192. M=129 1-4% slower, 6144x4096 at M=8192 about +10%. Bitwise equal on 148 cases. Script: `scripts/sm120_fp8_wave_tiles_77091/` |
| [#77912](https://github.com/vllm-project/vllm/pull/77912#issuecomment-8098087055) | FlashInfer drops the attention soft-cap (Gemma 2) | Real on SM12x: decode max err 0.23-1.16 on main (XQA), 0.001 with the PR. PR tests 30 passed. Decode not slower, SWA 4x faster. Script: `scripts/flashinfer_softcap_77912/` |
| [#77826](https://github.com/vllm-project/vllm/pull/77826#issuecomment-8071379112) | DSv4.1 mHC boundary kernel for SM12x, used up to 128 tokens | GB10 crossover is 32 tokens: T=32 native 1.36x cold; past 32 TileLang 1-6% faster cold, up to 1.6x warm at 128 |
| [#77648](https://github.com/vllm-project/vllm/pull/77648#issuecomment-8071379527) | humming-kernels 0.1.21.post1 -> 0.1.22 | same unit tests. 128x128 block scales + FP8 inputs now run; uint4 M=256 2.7-3.5x, M 1024-4096 4.3-5.3x faster. WNA16 flat |
| [#76583](https://github.com/vllm-project/vllm/pull/76583#issuecomment-8000705739) | Prefer Humming over Marlin for dense WNA16 linears | Humming sum 1.29-1.35x int4, 1.63-1.65x int8 (weights from DRAM). Small batch even. Losses at 12288x4096 M=256 (int4 g128 0.80x, int8 0.77x). Order-dependent selection test failure also on main. Script: `scripts/humming_vs_marlin_76583/` |
| [#70465](https://github.com/vllm-project/vllm/pull/70465#issuecomment-8000683631) | Inkling 2 native MXFP8 experts on SM12x, every tile | Full Mini MoE layer, M 1-8192: flat up to M=256 (worst 0.99x, inside drift), 1.07-1.09x at 512, 1.80-2.23x at 1024-8192. test_moe 109 passed. Script: `scripts/inkling2_mxfp8_ubench_70465/` |
| [#76894](https://github.com/vllm-project/vllm/pull/76894#issuecomment-7959234665) | bf16 F.linear + bias wrong on cuBLASLt 13 split-K (SM120 fix) | Same bug on GB10: 14/48 Qwen2.5 QKV cases bad by default, 0/48 with the flag off. Fix gates exact (12, 0), so GB10 is missed; family(120) covers both. Flag cost sum 1.01x. Script: `scripts/bf16_bias_splitk_76869/` |
| [#76577](https://github.com/vllm-project/vllm/pull/76577#issuecomment-7959239862) | SiluAndMul -> Humming linear act-quant fusion | 260 tests pass. Fused vs unfused sum mxfp8 1.14-1.15x, nvfp4 1.20x, up to 1.30x at M=256, flat at decode. Script: `scripts/humming_silu_fusion_76577/` |
| [#76110](https://github.com/vllm-project/vllm/pull/76110#issuecomment-7921344120) | QuantizedActivation fusion for Humming linears (Qwen3.5 norms) | PR untested on SM12x; on GB10 contract 14 passed, norm-quant 221 passed, NVFP4 row-major SF W4A4 runs. Norm -> linear fused vs unfused 1.02x sum, up to 1.11x at M=256, flat at decode (weight-read bound). Script: `scripts/humming_qact_fusion_76110/` |
| [#75970](https://github.com/vllm-project/vllm/pull/75970#issuecomment-7919432130) | DSv4.1 indexer: native next_n paged MQA logits vs flattened | 48 cells bit-exact. Sum 16495 -> 9477 us hot, 19784 -> 11680 cold, up to 4.2x at next_n 4/5/8. next_n=3 weak: 16 x 16k H32 164 -> 310 us (0.52x, 3 runs), L2 reuse alignment on 48 SMs. Script: `scripts/indexer_native_next_n_75970/` |
| [#75930](https://github.com/vllm-project/vllm/pull/75930#issuecomment-7891432294) | QuACK Walsh-Hadamard kernel for linear input rotation | probe takes 32-16384; 32768 needs 196608 B smem vs 101376 on sm_121a, so the 16384 cap holds. QuACK 2.6-12.5x over the fp32 matmul path, sum 32674 -> 5611 us, same error. Script: `scripts/hadamard_quack_75930/` |
| [#75946](https://github.com/vllm-project/vllm/pull/75946#issuecomment-7890519128) | Mistral 5 `w_decay_beta` decode GEMM to ll_bf16 on SM12x | M<=4 1.5-10.9x over cuBLAS. M>=5 with (6,4) slower than cuBLAS at N=96 M 8-32 (13.88 vs 5.35 us at M=32); with #75503 (2,4) every cell >= cuBLAS. Sum 185.1 / 73.6 / 42.1 us. Script: `scripts/decay_beta_ll_bf16_75946/` |
| [#75723](https://github.com/vllm-project/vllm/pull/75723#issuecomment-7876854646) | Inkling 2 SM12x ll GEMM test: fp64 bound at both shapes | 16/16 pass main and PR. Worst error over rounding 7.88e-4 (6552x2304), 1.14e-5 (131x130), same as SM120, so 2e-3 holds. `torch.mm` matches the kernel only at 2-104 rows here. Script: `scripts/ll_gemm_test_75723/` |
| [#75503](https://github.com/vllm-project/vllm/pull/75503#issuecomment-7870773284) | ll_bf16 router GEMM split-K (6,4) -> (2,4) on SM12x | sum over 8 shapes x 7 M: cuBLAS 525.7 µs, (6,4) 709.9, (2,4) 303.9. (2,4) holds on 48 SMs; only loses at M=32, K>=6144, N=256 (~3-6%). Script: `scripts/ll_bf16_router_75503/` |
| [flashinfer#11089](https://github.com/flashinfer-ai/flashinfer/pull/11089) | GDN prefill `use_cp="auto"` takes the HBM threshold on GB10 | 1 x 16 and 2 x 8 v-heads go to CP, 1.6-2.1x slower than regular; fix counts GB10 as non-HBM, other shapes unchanged. Script: `scripts/gdn_cp_gb10_flashinfer/` |
| [#75615](https://github.com/vllm-project/vllm/pull/75615#issuecomment-7846932216) | cuteDSL ll_fp32w for fp32 MoE router GEMM on SM12x | inside the PR caps: bf16 M<=16 2.28x over cuBLAS, 0/54 losses; fp32 M<=4 2.13x, 1/27 (Kimi-K2 M=4). Above the caps it loses, so 16 / 4 hold on GB10 too. Script: `scripts/ll_fp32w_router_75615/` |
| [#75563](https://github.com/vllm-project/vllm/pull/75563#issuecomment-7846931567) | MXFP4 linear kernel pick on SM12x | main picks FlashInfer for W4A4 and it errors at the first GEMM; PR picks Marlin. b12x MXFP4 GEMM does not compile yet (flashinfer#9606). Script: `scripts/mxfp4_gate_75563/` |
| [#75384](https://github.com/vllm-project/vllm/pull/75384#issuecomment-7824970601) | prefer b12x over FlashInfer CUTLASS for MXFP8 linears on SM12x | CUDA graph, cold L2: b12x 2.6-3.8x faster at M<=16, tie at M 32-128 (within ~5%), 1.3-1.5x at M=512; CUTLASS mm_mxfp8 3-8x slower at M=8192. Eager b12x has a ~150 µs launch floor. Script: `scripts/mxfp8_b12x_75384/` |
| [#75312](https://github.com/vllm-project/vllm/pull/75312#issuecomment-7815101002) | KV offload CPU->GPU swap: device-sized Triton grid | GB10: DMA 0.4-39 GiB/s vs Triton ~100 at every page size up to 1 MiB, so the 28 KiB DMA cutoff is 2.6-10x slower here. PR grid (28 programs) 2.3x at 1 KiB, 96 programs 3x more. Script: `scripts/kv_offload_swap_75312/` |
| [#74853](https://github.com/vllm-project/vllm/pull/74853#issuecomment-7761881868) | GDN prefill: FlashInfer chunk-parallel (CP) cutoff 8192 -> 4096 tokens | CP on GB10 (48 SMs): 8 heads wins from ~3.5k, 16/32 heads 2-2.6x slower at every length up to 16k. `num_prefills * heads < SMs` still picks CP for 32 heads, so Qwen3.6-35B-A3B TP1 pays ~2.5x on GDN prefill above the cutoff. Script: `scripts/gdn_cp_cutoff_74853/` |
| [#58989](https://github.com/vllm-project/vllm/pull/58989#issuecomment-7692743234) | prefer Triton over DeepGEMM for block FP8 MoE on SM12x | large-M follow-up: Triton still wins at M=4096 on GB10 (-9% / -3%), loses at 8192 (+8% / +18%); SM120 crossed before 4096. GB10 serve default is 2048 batched tokens. Script: `scripts/fp8_moe_triton_vs_deepgemm_largeM_58989/` |
| [#74065](https://github.com/vllm-project/vllm/pull/74065#issuecomment-7678077973) | keep FlashInfer GDN prefill under batch invariance | FlashInfer GDN prefill on sm_121: 9000-token seq alone vs packed with 9 others, no CP, 0 diff (output and state). CP on vs off: 5977878/18432000 outputs differ. SM12x can use the same path. Script: `scripts/gdn_fi_prefill_bi_74065/` |
| [#73160](https://github.com/vllm-project/vllm/pull/73160#issuecomment-7562187053) | small-batch NVFP4 MoE with BF16 activations for b12x on SM12x | CUDA 13.0 (DGX OS) ptxas rejects `cvt.rn.bf16x2.e2m1x2`, CMake min is 12.8 so a 12.8-13.0 source build fails; 13.2/13.5 OK. Built with 13.5: 12/12 new tests. 1-4% faster than b12x W4A4 up to 8 tokens, 3-5% slower at 16. Script: `scripts/nvfp4_moe_w4a16_73160/` |
| [#73085](https://github.com/vllm-project/vllm/pull/73085#issuecomment-7713430192) | small-batch FP8 GEMM for per-tensor FP8 linears on SM12x | 12-15 vs tuned bmm_fp8: SM120 size caps too low on GB10 (28672x4096 cap 2, skinny -7..-13% at M=4-8); only K=14336 crosses (M 4-8). Earlier: 101/101 tests on GB10. 1.1-1.4x vs bmm_fp8 at most shapes, but K=14336 even at M=8 and ~5% slower at M=12-16 (3 runs). Script: `scripts/fp8_skinny_mm_73085/` |
| [#72760](https://github.com/vllm-project/vllm/pull/72760#issuecomment-7514409555) | FlexAttention direct-build BLOCK_M on <144 KiB smem GPUs | hd=256 (128,64) out of resource on main, fixed by PR. PR first halved BLOCK_M for every head_dim (hd 64/128 1.6-1.8x slower on GB10, hd=256 at 64 ~16% faster than 32). Author switched to cap only for head_dim > 128, stop at 64, in 5558b0d after my numbers. Script: `scripts/flex_direct_build_block_m_72760/` |
| [#72560](https://github.com/vllm-project/vllm/pull/72560#issuecomment-7497103760) | Qwen4Exp hc_down_silu split-K table for SM120 | gate was exact sm_120 (GB10 kept the SM100f table), widened to family(120) after my numbers. On GB10 the SM120 table is 1.3-2.4x faster (SM100f loses to cuBLAS from M=17). Script: `scripts/hc_down_silu_splitk_72560/` |
| [#72427](https://github.com/vllm-project/vllm/pull/72427#issuecomment-7479884769) | bounded 1-CTA radix top-k for <128 KiB smem (QSA/DSA indexer) | 1.2-7.2x on most shapes, but bs 1-2 at 96K-139K cols 0.68-0.96x (DSA k=2048 bs<=4 at 64K 0.86-0.90x). Author added a single-wave guard after my numbers; at aa7f0df those cases are 0.99-1.00x, wins kept ([re-check](https://github.com/vllm-project/vllm/pull/72427#issuecomment-7515898571)). Script: `scripts/persistent_topk_bounded_72427/` |
| [#71924](https://github.com/vllm-project/vllm/pull/71924) | Triton head-256 prefill launch on SM120 w/ quantized KV | gate was exact sm_120, widened to family(120) after my numbers. New launch on GB10: 1.32-1.84x at 512/2048 tokens, bit-identical. Script: `scripts/triton_head256_prefill_71924/` |
| [#71783](https://github.com/vllm-project/vllm/pull/71783#issuecomment-7403783737) | Qwen4Exp small-M HC up/gate/mix kernel on SM120 | gate was exact sm_120 (GB10 skipped), widened to family(120) in 9317f8d. Kernel on GB10: 1.4-2.8x at M 1-8 and 32, M=16 a wash. Script: `scripts/hc_up_gate_mix_71783/` |
| [#71186](https://github.com/vllm-project/vllm/issues/71186#issuecomment-7363488262) | Qwen3-Embedding-4B pooling hangs at startup on GB10 | no repro: 0.34.0 up in 65 s, nightly 75 s. Diff vs reporter: driver 580.178 / kernel 7.0 vs 580.159 / 6.17 |
| [#69595](https://github.com/vllm-project/vllm/pull/69595) | split large-M FP8 / NVFP4 GEMMs on GB10, B cutoff | 16-22 MiB sweep: NVFP4 cliff from ~17 MiB, FP8 from ~18 MiB at 8192 rows. Author moved the FP8 cutoff to 17 MiB in 5e2f8c60. Script: `scripts/gemm_cutoff_69595/` |
| [#73563](https://github.com/vllm-project/vllm/pull/73563#issuecomment-7612464610) | Step5 DSA on SM120 via Triton MQA logits | Gates are exact 12.0: GB10 (12.1) is rejected by the backend and falls to FlashInfer `fp8_paged_mqa_logits` (supports only 100/103/107). Fixed in 0b07770 (major == 12): 19 passed on GB10, (12, 1) now supported. |
| [#73348](https://github.com/vllm-project/vllm/pull/73348#issuecomment-7583336127) | Qwen4Exp Triton HC up+gate-mix on SM120 above 32 tokens | PR keeps GB10 on the unfused path; on GB10 the Triton kernel is 1.4x (M<=128) to ~2x (M>=512) faster. Script: `scripts/hc_up_gate_mix_73348/` |
| [flashinfer#10166](https://github.com/flashinfer-ai/flashinfer/pull/10166) (mine) | SM120 FP8 FMHA kernels allowed on SM12x | GB10: 6 passed / 78 skipped -> 84 passed. Unblocks FP8 attention for vllm#66987 / #66793 on DGX Spark |
| [#71093](https://github.com/vllm-project/vllm/pull/71093) (mine) | Humming instead of Marlin for gpt-oss MXFP4 MoE on SM12x | gpt-oss-20b: prefill 289 -> 254 ms (2048 tok), bs8 decode 213 -> 220 tok/s, GSM8K 0.895 -> 0.900 |
| [#71026](https://github.com/vllm-project/vllm/issues/71026#issuecomment-7317058344) | Qwen3.8-27B decode garbage on sm_120 | not reproducible on GB10 with 0.33.0 or nightly; points at sm_120 / vGPU |
| [#70886](https://github.com/vllm-project/vllm/pull/70886#issuecomment-7317059179) | poll AsyncOutput copy event on Thor | GB10 (also integrated) has no late step or spin: 11-12 % CPU, so Thor-only is right |
| [#70823](https://github.com/vllm-project/vllm/pull/70823) (mine) | Humming instead of Marlin for NVFP4 W4A16 on SM121 | Muse-Glimmer-30B-NVFP4: prefill 2191 -> 1366 ms (2048 tok), GSM8K 0.880 -> 0.900 |
| [#70473](https://github.com/vllm-project/vllm/pull/70473#pullrequestreview-6105303305) | Inkling 2 defer same-step prefix hits on short-conv state | 5 copies per batch, run-to-run bitwise 0/50 -> 50/50, hits kept; new tests 3 fail on base / 3 pass |
| [#74446](https://github.com/vllm-project/vllm/pull/74446#issuecomment-7721475914) | MRV2 small D2H readbacks via UVA SM writes | 5/5 tests. Behind a 256 MiB D2H: 5473 -> 35 us. Idle host cost per call 7.7 -> 20.6 us. Script: `scripts/uva_d2h_74446/` |
| [#70573](https://github.com/vllm-project/vllm/issues/70573#issuecomment-7259421428) | Qwen3-32B W4A16 device-side assert on 216K/122K docs | no repro on 0.33 dev: 200 in 197 s / 132 s. 98304 needs YaRN + `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` |
| [#70273](https://github.com/vllm-project/vllm/issues/70273) | NVFP4 server hangs / IMAs with a 2nd busy process on the GPU | reproduced; async scheduling + piecewise CUDA graphs + contention. `--no-async-scheduling` 32/32 x2, async on 0/32. Reporter confirmed on RTX PRO 5000/6000 (17/17 runs pass with the flag). Script: `scripts/colocated_70273/` |
| [#70567](https://github.com/vllm-project/vllm/pull/70567#issuecomment-7251074077) | fused SM120 MXFP4 MoE input quant + expert scatter | gate was exact sm_120; author widened it to SM12.x in 1164348 (I am co-author). GB10: 12/12 new tests, the replaced step 16.4 -> 4.1 us (2 tok), 66.8 -> 14.5 us (64 tok, V4-Pro shape) |
| [#70465](https://github.com/vllm-project/vllm/pull/70465#issuecomment-7234769506) | Inkling 2 native MXFP8 prefill experts | gate was exact sm_120, so GB10 got nothing; with family(120): 37/37 tests, TTFT -3.1% (4096 tok), -4.7% (3325 tok). Gate widened in the PR. |
| [#70466](https://github.com/vllm-project/vllm/pull/70466#issuecomment-7237432967) | Inkling 2 fused prefill controller | same exact-sm_120 gate; with family(120): 9/9 tests, TTFT -1.1 to -3.3% |
| [#69976](https://github.com/vllm-project/vllm/pull/69976#issuecomment-7236149620) | Inkling 2 serving-shape warmup | first 8k prompt 11.1 s -> 2.8 s, start-up +115 s |
| [#70043](https://github.com/vllm-project/vllm/issues/70043#issuecomment-7226651314) | Inkling 2 same-step prefix-hit race | run-to-run bitwise 0/50 -> 50/50 |
| [#70471](https://github.com/vllm-project/vllm/pull/70471#issuecomment-7237766143) | Inkling 2 batch invariance | 64-192 token cache hits exact; a 320-token hit still drifts (GB10 only so far) |
| [#70266](https://github.com/vllm-project/vllm/issues/70266#issuecomment-7223013380) | prefix caching changes logprobs | reproduced on GB10 with plain text, every hit drifts |
| [#70334](https://github.com/vllm-project/vllm/pull/70334#issuecomment-7222799708) | Inkling 2 SM120 MoE decode tiling | flat on GB10, bs8 +3% slower |
| [#70556](https://github.com/vllm-project/vllm/pull/70556#issuecomment-7247924750) | SM120 DeepGEMM FP4 MoE padding | 160 tests pass, new regression test fails on base |
| [#77305](https://github.com/vllm-project/vllm/pull/77305#issuecomment-8039853562) | fused MLP activation + input quant | NVFP4 MLP 1.10-1.12x, output same; no change on the default MXFP8 path |
| [#77357](https://github.com/vllm-project/vllm/pull/77357#issuecomment-8041420654) | Inkling 2 MoE sub-tiles on SM120 | NVFP4 0.88-0.96x at M 769-2048 with the PR tile; (128,128,8) gives 1.22x at 2048, 1.41x at 4096 |

My merged vLLM PRs from this box: [#65783](https://github.com/vllm-project/vllm/pull/65783) (no cuDNN FP8 ViT attention on SM 12x), [#69021](https://github.com/vllm-project/vllm/pull/69021) (Inkling 2 TMA path on SM12x, 1.2-1.5x),
[#57378](https://github.com/vllm-project/vllm/pull/57378) (NVML fallback on GB10), [#58149](https://github.com/vllm-project/vllm/pull/58149), [#58232](https://github.com/vllm-project/vllm/pull/58232), [#54048](https://github.com/vllm-project/vllm/pull/54048).

## Scripts

- `scripts/overlay.sh`: run a PR commit without building it (python from the commit, `.so` from a local build, rest from a nightly wheel)
- `scripts/go.sh`: run `run.sh` with a 5 s temperature log and a 90 C kill switch
- `scripts/prefix_cache_drift.py`: send each prompt twice, compare logprobs with prefix caching on vs off
- `scripts/d2h_wait_79716/`: CPU time and latency of the D2H wait, helper alone (`measure.py`) and served (`serve1.py`)
- `scripts/pinned_compaction_79460/`: fragmentation score (`frag.py`) and matmul time during the kernel's own compaction passes (`passes2.py`)
- `scripts/b12x_wo_a_bmm_77813/`: grouped MXFP8 BMM, emulation vs b12x in a CUDA graph
- `scripts/xqa_offline_78304/`: FlashInfer decode with the prebuilt packages hidden and HTTP blocked
- `scripts/inkling2_launch_order_77357/`: Inkling 2 Mini MoE layer, NVFP4, main vs PR with and without the launch order swap
- `scripts/nvfp4_spec_79050/`: NVFP4 KV cache, n-gram spec decode and ms per decode step at short contexts (#79050)
- `scripts/gdn_cp_host_time_fi11558/`: host time per GDN prefill call behind a busy GPU (flashinfer#11558)
- `scripts/dg_two_sweeps_96/`: DeepGEMM MQA logits, one vs two sweeps (DeepGEMM#96)
- `scripts/bi_tiles_78359/`: batch-invariant tile timings, FP8 and NVFP4 (#78359)
- `scripts/mistral5_idx16_78318/`: 16 vs 32 indexer heads through DeepGEMM MQA logits (#78318)
- `scripts/bnb_moe_fp4_e2e/`: tiny fp4 / nf4 MoE through `LLM.generate` vs fp16 weights (bnb-plugin#14)
- `scripts/sm120_fp8_wave_tiles_77091/`: FP8 CUTLASS tile rules, main vs PR, kernel built alone; `bench_m129_256.py` = 64x64 vs 64x128 at M 129-256, mostly 1-3% slower, limited by memory (#77091)
- `scripts/flashinfer_softcap_77912/`: FlashInfer soft-cap error and decode time, main vs PR (#77912)
- `scripts/mhc_sm120_77826/`: TileLang vs native mHC boundary, kernel built alone (#77826)
- `scripts/humming_0122_77648/`: humming 0.1.21.post1 vs 0.1.22, block scales + WNA16 (#77648)
- `scripts/ttft_probe.py`: one request, `max_tokens=1`, whole-request time
- `scripts/humming_nvfp4_w4a16/`: Marlin vs Humming vs CuTe-DSL prefill/decode probe for a W4A16 NVFP4 model (#65560, #70823)
- `scripts/gemm_cutoff_69595/`: whole vs row-split FP8 / NVFP4 GEMM around the 16 MiB weight cutoff (#69595)
- `scripts/colocated_70273/`: 2 servers on one GPU, bench + embedding load (#70273)
- `scripts/triton_head256_prefill_71924/`: Triton unified attention head 256, main launch vs #71924 launch, fp8 per-tensor and per-token-head KV
- `scripts/persistent_topk_bounded_72427/`: stock persistent_topk vs #72427 bounded radix top-k, standalone builds, QSA/DSA shapes
- `scripts/hc_up_gate_mix_71783/`: fused small-M HC up/gate/mix vs F.linear + hc_gate_mix (#71783), CUDA graph replay
- `scripts/moe_quant_scatter_bench.py`: old quant+permute vs fused `quantize_and_scatter` (#70567), CUDA graph replay

## How I compare

- A/B/B/A in fresh processes, and I report the drift between the two A runs
- fresh `TRITON_CACHE_DIR` and `VLLM_CACHE_ROOT` per run when start-up or compile time matters
- one heavy job at a time, `--gpu-memory-utilization` 0.6-0.7
