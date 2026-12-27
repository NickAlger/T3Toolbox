import numpy as np, time, jax, jax.numpy as jnp, sys, functools
jax.config.update('jax_enable_x64', True)
import t3toolbox as t3t, t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.backend.algebra import utv_operations as utv, ufv_conversions as ufc, ut3_masking as um, ufv_masking as ufm
from t3toolbox.backend.sampling import utv_sampling as us, ut3_sampling as u3
C=[]; jax.monitoring.register_event_duration_secs_listener(lambda e,d,**k: C.append((e,d)))
def compiled():
    n=sum('backend_compile' in e for e,d in C); t=sum(d for e,d in C if 'jaxpr_trace' in e or 'jaxpr_to_mlir' in e or 'backend_compile' in e); C.clear(); return n,t
T=t3t.TuckerTensorTrain; rng=np.random.default_rng(0); shape=(10,)*4; M=2000; np.random.seed(0)
idx=np.stack(np.meshgrid(*[np.arange(1,11)]*4,indexing='ij')); A=1/(idx[0]+2*idx[1]+3*idx[2]+4*idx[3]); target=T.t3svd_dense(A,rtol=1e-9)[0]; target=target*(1/float(target.norm()))
ww=[rng.standard_normal((M,N)) for N in shape]; ww=[w/np.linalg.norm(w,axis=1,keepdims=True) for w in ww]; y=jnp.asarray(target.apply(ww)); W=jnp.asarray(np.stack(ww))
add=lambda u,v,s=1.: tuple(a+s*b for a,b in zip(u,v))
dot=lambda u,v: sum(jnp.sum(a*b) for a,b in zip(u,v))
@jax.jit
def linearize(cores,masks):                                   # the point, its frame, and the gradient
    frame,fm,centers=ufc.ut3_orthogonal_representations(cores,shape,masks)
    r=u3.ut3_apply(um.ut3_apply_masks(cores,shape,masks),W)-y
    fr=ufm.ufv_apply_frame_masks(frame,shape,fm)
    g=utv.utv_orthogonal_gauge_projection(frame,us.utv_apply_transpose(fr,W,r),shape,fm)
    return frame,fm,centers,g,.5*jnp.sum(r**2)
@jax.jit
def step(frame,fm,centers,g,radius,eta):                      # Steihaug's CG, and the retraction
    fr=ufm.ufv_apply_frame_masks(frame,shape,fm); P=lambda v: utv.utv_orthogonal_gauge_projection(frame,v,shape,fm)
    H=lambda v: P(us.utv_apply_transpose(fr,W,us.utv_apply(fr,v,W)))
    tol2=(eta**2)*dot(g,g)
    def body(s):
        p,r,d,rr,i,done=s; Hd=H(d); dHd=dot(d,Hd); a=rr/dHd
        q=add(p,d,a); out=dot(q,q)>radius**2; pd,dd,pp=dot(p,d),dot(d,d),dot(p,p)
        tau=(-pd+jnp.sqrt(jnp.maximum(pd*pd+dd*(radius**2-pp),0)))/dd; a=jnp.where(out,tau,a)
        p=add(p,d,a); r=add(r,Hd,-a); rn=dot(r,r); return p,r,add(r,d,rn/rr),rn,i+1,out
    r0=tuple(-a for a in g); s=jax.lax.while_loop(lambda s:(s[3]>tol2)&(s[4]<200)&~s[5],body,(tuple(0*a for a in g),r0,r0,dot(r0,r0),0,False))
    p=s[0]; pred=dot(g,p)+.5*jnp.sum(us.utv_apply(fr,p,W)**2); new,nm=utv.utv_retract(frame,centers,p,shape,fm); return new,nm,pred,jnp.sqrt(dot(p,p)),s[5],s[4]
n=r=6
def grown(cores,masks,level):                                 # host: zeros at the new slots, which become real
    B,G=um.ut3_apply_masks(tuple(map(np.asarray,cores)),shape,tuple(map(np.asarray,masks))); pre=lambda k,w:(np.arange(w)<np.asarray(k)[:,None])
    return (jnp.asarray(B),jnp.asarray(G)),(jnp.asarray(pre([level]*4,n)),jnp.asarray(pre([1]+[level]*3+[1],r)))
u=ut3.UniformTuckerTensorTrain.from_t3(T.zeros(shape,(1,)*4,(1,)*5),n=n,r=r); cores,masks=tuple(map(jnp.asarray,u.supercores)),tuple(map(jnp.asarray,u.masks.data)); g0=None; T0=time.perf_counter()
for level in range(1,6):
    if level>1: cores,masks=grown(cores,masks,level)
    compiled(); t=time.perf_counter(); radius=1.; steps=0; cg=0
    lin=linearize(cores,masks)
    for it in range(8):
        frame,fm,centers,g,f=lin; gn=float(jnp.sqrt(dot(g,g))); g0=g0 or gn
        if gn<1e-7*g0: break
        new,nm,pred,pn,hit,k=step(frame,fm,centers,g,radius,min(.5,(gn/g0)**.5)); trial=linearize(new,nm); rho=float(trial[4]-f)/float(pred); steps+=1; cg+=int(k)
        if rho<.25: radius=.25*float(pn)
        elif rho>.75 and bool(hit): radius*=2
        if rho>1e-4: cores,masks,lin=new,nm,trial
    dt=time.perf_counter()-t; k,ct=compiled(); x=ut3.UniformTuckerTensorTrain(*map(np.asarray,cores),shape,ut3.UT3Masks(*map(np.asarray,masks))).to_t3()
    print('ranks',x.tucker_ranks,x.tt_ranks,'steps',steps,'cg',cg,'| programs compiled %3d, compile %.1f s of %.1f s'%(k,ct,dt),'| error %.1e'%float((x-target).norm()),flush=True)
print('programs of linearize and step:',linearize._cache_size(),step._cache_size(),' total %.1f s'%(time.perf_counter()-T0))
