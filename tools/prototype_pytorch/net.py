#DNAscent detect CNN (R10.4.1 BrdU/EdU) re-implemented from the SavedModel's config and weights
import json, numpy as np, torch, torch.nn.functional as F
#folder holding the extracted model files (model_meta.json, weights_raw.npz, emb_*.npy) and the test dumps;
#defaults to this script's folder
import os
P = os.environ.get("DF_PROTO_DIR", os.path.dirname(os.path.abspath(__file__))) + "/"
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False

def load_layers():
    md=json.load(open(P+"model_meta.json")); layers=md['config']['layers']
    w=np.load(P+"weights_raw.npz"); W=lambda i,n: w[f"layer_with_weights-{i}|{n}|.ATTRIBUTES|VARIABLE_VALUE"]
    tv=lambda i: w[f"trainable_variables|{i}|.ATTRIBUTES|VARIABLE_VALUE"]
    spec=[]; idx=0
    for L in layers:
        cn,c=L['class_name'],L['config']; name=L.get('name',c.get('name')); inb=[x[0] for x in L['inbound_nodes'][0]] if L['inbound_nodes'] else []
        if cn in ('Conv1D','SeparableConv1D','BatchNormalization') or (cn=='TimeDistributed' and c['layer']['class_name'] in ('GRU','Dense')):
            i=idx; idx+=1
        else: i=None
        spec.append((cn,name,inb,c,i))
    return spec,W,tv

class Net:
    def __init__(self, dev):
        self.dev=dev; spec,W,tv=load_layers(); self.spec=spec
        T=lambda a: torch.tensor(np.ascontiguousarray(a),dtype=torch.float32,device=dev)
        self.p={}
        for cn,name,inb,c,i in spec:
            if cn=='Conv1D': self.p[name]=(T(W(i,'kernel').transpose(2,1,0)),T(W(i,'bias')))
            elif cn=='SeparableConv1D': self.p[name]=(T(W(i,'depthwise_kernel').transpose(1,2,0)),T(W(i,'pointwise_kernel').transpose(2,1,0)),T(W(i,'bias')))
            elif cn=='BatchNormalization': self.p[name]=tuple(T(W(i,k)) for k in ('gamma','beta','moving_mean','moving_variance'))
        self.gru1=tuple(T(tv(k)) for k in (0,1,2)); self.gru2=tuple(T(tv(k)) for k in (3,4,5)); self.dense=(T(tv(190)),T(tv(191)))
        self.emb_core=T(np.load(P+"emb_core_residual.npy")); self.emb_res=T(np.load(P+"emb_embedding_residual.npy"))
    @staticmethod
    def gru(x, mask, kernel, rec, bias, seq):
        #Keras GRU, reset_after=True, gates [z, r, h]; masked steps keep the previous state
        B,Tn,_=x.shape; H=rec.shape[0]; h=x.new_zeros(B,H); outs=[]
        xi=x@kernel+bias[0]
        for t in range(Tn):
            hr=h@rec+bias[1]
            z=torch.sigmoid(xi[:,t,:H]+hr[:,:H]); r=torch.sigmoid(xi[:,t,H:2*H]+hr[:,H:2*H])
            hh=torch.tanh(xi[:,t,2*H:]+r*hr[:,2*H:])
            hn=z*h+(1-z)*hh
            m=mask[:,t:t+1]; h=torch.where(m,hn,h)
            if seq: outs.append(h)
        return torch.stack(outs,1) if seq else h
    def __call__(self, core, res, sig, valid=None):
        #core,res: (N,) float; sig: (N,20). valid (N,) bool: False on the zero gaps between concatenated
        #reads; conv inputs are re-zeroed there, which is exactly each read's own 'same' zero padding
        x=sig.unsqueeze(-1); mask=sig!=0
        vm=None if valid is None else valid.to(sig.dtype)[None,None,:]
        z=(lambda a: a) if vm is None else (lambda a: a*vm)
        h1=self.gru(x,mask,*self.gru1,True); g=self.gru(h1,mask,*self.gru2,False)
        e1=self.emb_core[core.long()]; e2=self.emb_res[res.long()]
        act={'concatenate':torch.cat([e1,e2,g],-1).t().unsqueeze(0)}  #(1,C,N)
        for cn,name,inb,c,i in self.spec:
            if name in act or cn in ('InputLayer',) or name in ('time_distributed','time_distributed_1','time_distributed_2','core_residual','embedding_residual','concatenate'): continue
            a=act[inb[0]]
            if cn=='Conv1D':
                k,b=self.p[name]; act[name]=F.conv1d(z(a),k,b,padding=(k.shape[2]-1)//2)
            elif cn=='SeparableConv1D':
                dk,pk,b=self.p[name]; y=F.conv1d(z(a),dk,None,padding=(dk.shape[2]-1)//2,groups=a.shape[1]); act[name]=F.conv1d(y,pk,b)
            elif cn=='BatchNormalization':
                g_,be,mu,var=self.p[name]; s=g_*torch.rsqrt(var+1e-3); act[name]=a*s[:,None]+(be-mu*s)[:,None]
            elif cn=='Activation': act[name]=torch.tanh(a)
            elif cn=='Add': act[name]=act[inb[0]]+act[inb[1]]
            elif cn=='TimeDistributed':
                k,b=self.dense; act[name]=torch.softmax(a[0].t()@k+b,-1)
        return act['time_distributed_3']

def read_dump(path):
    raw=open(path,'rb').read(); off=0; out=[]
    while off<len(raw):
        N=int(np.frombuffer(raw,np.int64,1,off)[0]); off+=8
        f=np.frombuffer(raw,np.float32,N*25,off); off+=N*25*4
        out.append((f[:N],f[N:2*N],f[2*N:22*N].reshape(N,20),f[22*N:].reshape(N,3)))
    return out

GAP=8  #largest half-kernel (17 // 2)
def concat(reads):
    """reads: list of (core,res,sig) numpy -> concatenated arrays with GAP zero positions between reads, offsets"""
    tot=sum(len(r[0]) for r in reads)+GAP*(len(reads)+1)
    core=np.zeros(tot,np.float32); res=np.zeros(tot,np.float32); sig=np.zeros((tot,20),np.float32); valid=np.zeros(tot,bool); offs=[]
    o=GAP
    for c,r,s in reads:
        n=len(c); core[o:o+n]=c; res[o:o+n]=r; sig[o:o+n]=s; valid[o:o+n]=True; offs.append(o); o+=n+GAP
    return core,res,sig,valid,offs
