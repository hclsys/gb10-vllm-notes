import sys; sys.argv=[sys.argv[0]]
exec(open(sys.path[0]+"/bench.py").read().split("print(torch.cuda.get_device_name()")[0])
for B, ctx in [(16, 16384), (8, 16384), (32, 4096), (4, 262144)]:
    for nn in (2, 3, 4, 5):
        hf, hn, cf, cn, d, sm = case(B, ctx, 32, nn)
        print(f"{B}, {ctx}, 32, {nn} | {hf:8.2f} {hn:8.2f} x{hf/hn:4.2f} | {cf:8.1f} {cn:8.1f} x{cf/cn:4.2f} | {d:.1e} {sm}", flush=True)
