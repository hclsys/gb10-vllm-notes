# vllm#74446 UVA SM-write D2H readback on GB10 (12-15)

GB10 (DGX Spark, sm_121), PR head b1882c62b9 overlaid on the nightly venv. GPU clock locked to 2000 MHz (thermal). Cores 5-9,15-19.

- `pytest tests/v1/worker/test_async_output_uva_d2h.py`: 5 passed in 9.34s
- bench.py 256 (2 processes, A/B/B/A in each): 256 MiB D2H alone 5.64 ms

| per call, 256 B | main | PR |
|---|---|---|
| behind 256 MiB D2H on another stream | 5473 us | 35 us |
| idle, enqueue to event done | 20 us | 34 us |
| host time | 7.7 us | 20.6 us |

8 B and 4 KiB give the same numbers.

Host-time split of the PR path (breakdown*.py): bitwise_or + event.record 6.7 us, src reshape/view chain 2.8 us, `slot.uva_u8[:n].view()` 2.7 us, numpy lease view 1.8 us, acquire+release 0.55 us.

## ccae4db802 (gated on in-flight D2H, prebuilt typed views)

bench2.py = bench.py + `register_inflight_d2h(event.query)` for the bulk copy. Same setup, 2 processes.

- `pytest tests/v1/worker/test_async_output_uva_d2h.py`: 6 passed in 9.39s

| per call, 256 B | main | PR |
|---|---|---|
| behind 256 MiB D2H | 5467 us | 30 us |
| idle, enqueue to event done | 20 us | 20 us |
| host time | 7.7 us | 7.8 us |
