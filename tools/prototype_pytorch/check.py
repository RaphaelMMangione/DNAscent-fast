import sys, numpy as np, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from net import Net, read_dump, P
net=Net('cuda')
for ds in ['med','long']:
    g=read_dump(P+f"{ds}_gpu.bin"); c=read_dump(P+f"{ds}_cpu.bin")
    d_tc=0; d_tg=0; d_gc=0; npos=0
    with torch.no_grad():
        for (core,res,sig,og),(_,_,_,oc) in zip(g,c):
            o=net(torch.tensor(core,device='cuda'),torch.tensor(res,device='cuda'),torch.tensor(sig,device='cuda')).cpu().numpy()
            d_tc=max(d_tc,np.abs(o-oc).max()); d_tg=max(d_tg,np.abs(o-og).max()); d_gc=max(d_gc,np.abs(og-oc).max()); npos+=len(core)
    print(f"{ds}: {len(g)} reads {npos} pos | torch vs TF-CPU {d_tc:.2e} | torch vs TF-GPU {d_tg:.2e} | TF-GPU vs TF-CPU {d_gc:.2e}")
