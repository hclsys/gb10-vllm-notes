# node fragmentation score as in mm/compaction.c (order 9, zones weighted by present pages)
import re
def score(order=9):
    pres={}; z=None
    for l in open("/proc/zoneinfo"):
        m=re.match(r"Node (\d+), zone\s+(\S+)",l)
        if m: z=m[2]
        m=re.match(r"\s+present\s+(\d+)",l)
        if m: pres[z]=int(m[1])
    tot=sum(pres.values()); s=0; out={}
    for l in open("/proc/buddyinfo"):
        p=l.split(); n=p[3]; c=list(map(int,p[4:]))
        free=sum(x<<i for i,x in enumerate(c)); big=sum(x<<i for i,x in enumerate(c) if i>=order)
        e=(free-big)*100//free if free else 0
        out[n]=(e,free*4//1024); s+=pres.get(n,0)*e//(tot+1)
    return s,out
if __name__=="__main__": print(score())
