#full comparison of two .detect files: same reads (as a multiset of headers), same positions/kmers per read, max abs diff
import sys, collections, gzip
def load(p):
    reads=collections.defaultdict(list); cur=None; n=0
    for line in (gzip.open(p, 'rt') if p.endswith('.gz') else open(p)):
        if line[0]=='#': continue
        if line[0]=='>': cur=[]; reads[line.rstrip('\n')].append(cur); continue
        f=line.rstrip('\n').split('\t'); cur.append((f[0],f[3],float(f[1]),float(f[2]))); n+=1
    return reads,n
a,na=load(sys.argv[1]); b,nb=load(sys.argv[2])
hdr_same = {k:len(v) for k,v in a.items()} == {k:len(v) for k,v in b.items()}
maxd=0.0; mism=0; over=collections.Counter()
for k in a:
    if k not in b: continue
    for ra,rb in zip(sorted(a[k]),sorted(b[k])):
        if len(ra)!=len(rb) or any(x[0]!=y[0] or x[1]!=y[1] for x,y in zip(ra,rb)): mism+=1; continue
        for x,y in zip(ra,rb):
            d=max(abs(x[2]-y[2]),abs(x[3]-y[3])); maxd=max(maxd,d)
            if d>1e-6: over['>1e-6']+=1
            if d>1e-5: over['>1e-5']+=1
print(f"reads {sum(map(len,a.values()))} vs {sum(map(len,b.values()))}, positions {na} vs {nb}, same read set: {hdr_same}, reads with different positions/kmers: {mism}, max diff {maxd:.2e}, positions differing {dict(over)}")
