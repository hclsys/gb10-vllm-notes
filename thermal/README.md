# DGX Spark hard power-off: what fixed it on my box

## Symptom

- The box powers off under sustained load. There is no kernel log, no Xid and no OOM.
- It happened 2-3 times in 27 days.
- A speech-enhancement job (SGMSE+) killed it about 2 minutes in, twice.
- It matches NVIDIA forum topic 378315 (same BIOS 5.36_0ACUM018). NVIDIA calls it a known issue.

## What I found

- The hottest sensor is on the CPU side (acpitz zones), not the GPU. `nvidia-smi` reads 9-20 C lower.
- `nv-cpu-governor.service` sets the `performance` governor at every boot, so the fast X925 cores sit at 3.9 GHz.
- The GPU busy clock was already about 2.4 GHz before any cap.

## Fix

- `dgx-thermal-caps.sh` runs once at boot, from `dgx-thermal-caps.service`. It sets:
  - governor `schedutil`;
  - fast X925 cores at most 2.0 GHz;
  - small A725 cores at most 1.6 GHz;
  - GPU `nvidia-smi -lgc 300,2000`.
- `nv-cpu-governor.service` is masked.
- `revert_caps.sh` undoes all of it.

## Results (hottest sensor, same tests, nothing else running)

| Test | No caps | GPU 2.4 GHz cap | GPU 2.0 GHz cap (kept) |
|---|---|---|---|
| 6 busy CPU fast cores | 95 C, stopped | 66 | 67 |
| vLLM serve, Qwen3.6-35B-A3B-FP8, c8 | 82 C, 172.5 tok/s | 79, 170.1 | 72, 158.7 (-8%) |
| vLLM + 6 busy cores | the load that crashed it | 85 | 79 |
| heavy prompts (7680 in / 16 out, c4) | not run | 89, TTFT 1.96 s | 74, TTFT 2.09 s (+6%) |

- **SGMSE+ (crashed twice before, each time within about 2 min):**
  - caps only: ran 24 min without a crash, peak 87 C;
  - caps plus a desk fan blowing down on the box: finished 42/42 clips, mean 76 C.
- **Cost:** about 8% decode throughput and 6% prefill latency.

## Install

```bash
sudo install -m 755 dgx-thermal-caps.sh /usr/local/sbin/
sudo install -m 644 dgx-thermal-caps.service /etc/systemd/system/
sudo systemctl mask nv-cpu-governor.service
sudo systemctl enable --now dgx-thermal-caps.service
```
