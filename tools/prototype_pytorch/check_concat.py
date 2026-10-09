import sys, time, numpy as np, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from net import Net, read_dump, concat, P
net=Net('cuda'); T=lambda a: torch.tensor(a,device='cuda')
for ds in ['med','long']:
    c=read_dump(P+f"{ds}_cpu.bin")
    core,res,sig,valid,offs=concat([(a,b,s) for a,b,s,_ in c])
    with torch.no_grad():
        o=net(T(core),T(res),T(sig),T(valid)).cpu().numpy()
        torch.cuda.synchronize(); t=time.perf_counter()
        for _ in range(5): net(T(core),T(res),T(sig),T(valid))
        torch.cuda.synchronize(); dt=(time.perf_counter()-t)/5
    d=max(np.abs(o[off:off+len(r[0])]-r[3]).max() for off,r in zip(offs,c))
    npos=sum(len(r[0]) for r in c)
    print(f"{ds}: concat of {len(c)} reads ({len(core)} positions incl. gaps) vs TF-CPU max diff {d:.2e}; {dt*1e3:.1f} ms = {dt/npos*1e6:.3f} us/pos")
