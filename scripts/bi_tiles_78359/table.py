import csv,glob
L=lambda p:[r for r in csv.reader(open(p)) if len(r)>4 and r[0].isdigit()]
a,b=[{tuple(map(int,r[:3])):r for r in L(f"fp8_{i}.csv")} for i in (1,2)]
print("FP8 rows",len(a),len(b),"bitwise",all(r[10]=="True" for d in(a,b) for r in d.values()))
print("N K M | PR pick | 64x64 us run1/run2 | 128x128 us run1/run2 | 128/64 run1 run2")
for k in a:
    x,y=a[k],b[k]; q=lambda r:(float(r[15]),float(r[17]))
    (p,s),(p2,s2)=q(x),q(y); print(*k,"|",x[4],f"| {p} {p2} | {s} {s2} | {s/p-1:+.1%} {s2/p2-1:+.1%}")
R={}
for p in sorted(glob.glob("fp4_*_bi*.csv")):
    for r in L(p): R.setdefault(tuple(map(int,r[:3])),[]).append((float(r[3]),r[4]))
print("NVFP4 us: 256x128(BI1) 128x128(BI0) BI0 BI1 | main/PR speedup | drift BI1, BI0")
for k,v in R.items():
    t=[x[0] for x in v]; print(*k,t,f"| {(t[0]+t[3])/(t[1]+t[2]):.2f}x | {t[3]/t[0]-1:+.1%} {t[2]/t[1]-1:+.1%} | bits",len({x[1] for x in v})==1)
