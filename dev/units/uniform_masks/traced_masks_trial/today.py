import numpy as np, time, jax, logging, sys
jax.config.update('jax_enable_x64', True)
import t3toolbox as t3t, t3toolbox.optimizers as topt, t3toolbox.fitting as F, t3toolbox.uniform_tucker_tensor_train as ut3
from jax import monitoring
C=[]
monitoring.register_event_duration_secs_listener(lambda e,d,**k: C.append((e,d)))
def compiled():
    n=[d for e,d in C if 'backend_compile' in e]; t=sum(d for e,d in C if 'jaxpr_trace' in e or 'jaxpr_to_mlir' in e or 'backend_compile' in e); C.clear(); return len(n),t
T=t3t.TuckerTensorTrain; rng=np.random.default_rng(0); shape=(10,)*4; M=2000
np.random.seed(0)
idx=np.stack(np.meshgrid(*[np.arange(1,11)]*4,indexing='ij')); A=1/(idx[0]+2*idx[1]+3*idx[2]+4*idx[3]); target=T.t3svd_dense(A,rtol=1e-9)[0]; target=target*(1/float(target.norm()))
ww=[rng.standard_normal((M,N)) for N in shape]; ww=[w/np.linalg.norm(w,axis=1,keepdims=True) for w in ww]; y=target.apply(ww)
batch=F.ApplyBatch((),ww,y)
fixed=len(sys.argv)>1 and sys.argv[1]=='fixed'
x=T.zeros(shape,(1,)*4,(1,)*5)
n=r=6
tot=0
for level in range(1,6):
    ux=ut3.UniformTuckerTensorTrain.from_t3(x,**(dict(n=n,r=r) if fixed else {}))
    compiled(); t=time.perf_counter()
    ux,st=topt.newton_cg(t3t.MANIFOLD,batch.pack(N=ux.N),ux,use_jit=True,max_newton=8,gtol_rel=1e-4)
    dt=time.perf_counter()-t; k,ct=compiled(); x=ux.to_numpy().to_t3()
    print('ranks',x.tucker_ranks,x.tt_ranks,'widths n=%d r=%d'%(ux.n,ux.r),'steps',st['newton_steps'],'| programs compiled %3d, compile %.1f s of %.1f s'%(k,ct,dt),'| error %.1e'%float((x-target).norm()),flush=True)
    new=(level+1,)*4,(1,)+(level+1,)*3+(1,)
    x=x.resize(shape,*new)
