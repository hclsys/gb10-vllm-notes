# Save Mini MoE outputs at M=1024 (tile 128) and M=8192 (tile 256) for cross-tree compare.
import os

import torch

from tests.models.inkling2.bench_mini_moe import H, _layer


def test_dump(dist_init):
    moe = _layer(0)
    g = torch.Generator(device="cuda").manual_seed(7)
    out = {}
    for m in (1024, 8192):
        x = torch.randn(m, H, device="cuda", generator=g).bfloat16()
        out[m] = moe(x).float().cpu()
    torch.save(out, os.environ["OUT"])
