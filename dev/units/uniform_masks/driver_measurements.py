"""Times and compiled programs of the rank continuation driver, level by level, on the varied-rank target of examples/fit_varied_rank_tensor_newton_cg.py.

PYTHONPATH=<repo> python driver_measurements.py "dict(max_levels=8, max_passes=4)"
"""
import sys,time,numpy as np,jax
from jax import monitoring
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform as ut3
from t3toolbox.fitting import ApplyBatch
from t3toolbox.experimental.rank_continuation import fit_with_rank_continuation
np.random.seed(0)
S=(16,)*4; nf=(8,2,5,3)
xs=(np.arange(16)+.5)/16; A=sum(.85**p*np.einsum('i,j,k,l->ijkl',*[np.cos((p%n)*np.pi*xs) for n in nf]) for p in range(24)); A/=np.linalg.norm(A)
def meas(n):
    ww=[np.random.randn(n,16) for _ in S]; ww=[w/np.linalg.norm(w,axis=1,keepdims=True) for w in ww]
    y=np.einsum('ijkl,si,sj,sk,sl->s',A,*ww,optimize=True); return ApplyBatch((),ww,y+.01*np.sqrt(np.mean(y**2))*np.random.randn(n)).pack()
tr,va=meas(3000),meas(700)
events=[]; monitoring.register_event_duration_secs_listener(lambda e,s,**k: events.append((e,s)) if 'backend_compile' in e else None)
opts=eval(sys.argv[1]) if len(sys.argv)>1 else {}
t0=time.time()
def cb(rec,x,m):
    print(rec['level'],rec['tucker_ranks'],rec['tt_ranks'],rec['widths'],'newton',rec['newton_steps'],'cg',rec['cg_steps'],rec['stop_reason'],'train %.2e val %.2e'%(rec['train'],rec['val']),'g/g0 %.1e'%(rec['gradient']/rec['g0norm']),'passes',len(rec.get('movements',())),'start %.1f all %.1f s'%(rec.get('start_seconds',0),rec['seconds']),'compiled',len(events),'%.1f s'%sum(s for _,s in events),flush=True); del events[:]
(x,m),recs,why=fit_with_rank_continuation(ut3.MANIFOLD,tr,ut3.zeros(S,(1,)*4,(1,)*5),va,tau=3.,callback=cb,**opts)
print(why,'total %.1f'%(time.time()-t0),'error',np.linalg.norm(ut3.to_dense(x.to_numpy(),ut3.UT3Masks(*map(np.asarray,m.data)))-A))
