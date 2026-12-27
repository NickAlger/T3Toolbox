import numpy as np, jax, jax.numpy as jnp, traceback, sys
jax.config.update('jax_enable_x64', True)
import t3toolbox as t3t, t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.backend.algebra import utv_operations as utv, ut3_operations as uto, ut3_svd, ufv_conversions as ufc, ufv_operations as ufo, ut3_masking as um, ufv_masking as ufm, ut3_orthogonalization as uor
from t3toolbox.backend.sampling import utv_sampling as us, ut3_sampling as u3
rng=np.random.default_rng(0); shape=(8,9,10); n=r=5; N=10
def point(tr,br):
    np.random.seed(1); x=t3t.TuckerTensorTrain.randn(shape,tr,br); u=ut3.UniformTuckerTensorTrain.from_t3(x,N=N,n=n,r=r)
    cores,masks=u.supercores,u.masks.data
    frame,fm,centers=ufc.ut3_orthogonal_representations(cores,shape,masks)
    ww=np.random.default_rng(3).standard_normal((3,7,N)); y=np.random.default_rng(4).standard_normal(7)
    V,H=(np.random.randn(*s) for s in ufo.ufv_coordinate_shapes(frame)[:2])
    return dict(cores=cores,masks=masks,frame=frame,fm=fm,centers=centers,ww=ww,y=y,v=(V,H))
P=[point((2,3,2),(1,2,2,1)),point((3,3,3),(1,3,3,1)),point((4,5,2),(1,4,2,1))]
J=lambda t: jax.tree_util.tree_map(jnp.asarray,t)
B=jnp.bool_
F={
 'mask the cores':            lambda q: um.ut3_apply_masks(q['cores'],shape,q['masks']),
 'mask the frame':            lambda q: ufm.ufv_apply_frame_masks(q['frame'],shape,q['fm']),
 'apply(x)':                  lambda q: u3.ut3_apply(um.ut3_apply_masks(q['cores'],shape,q['masks']),q['ww']),
 'tangent apply J v':         lambda q: us.utv_apply(*utv.utv_apply_masks(q['frame'],q['v'],shape,q['fm']),q['ww']),
 'transpose J^T r':           lambda q: us.utv_apply_transpose(ufm.ufv_apply_frame_masks(q['frame'],shape,q['fm']),q['ww'],q['y']),
 'riesz':                     lambda q: utv.utv_orthogonal_gauge_projection(q['frame'],q['v'],shape,q['fm']),
 'gauge':                     lambda q: utv.utv_oblique_gauge_projection(q['frame'],q['v'],shape,q['fm']),
 'coordinate dot':            lambda q: utv.utv_corewise_inner(q['v'],q['v'],shape,ufm.ufv_coordinate_masks(q['fm']),0),
 'frame at a point':          lambda q: ufc.ut3_orthogonal_representations(q['cores'],shape,q['masks']),
 'T3-SVD, ranks capped':      lambda q: ut3_svd.ut3svd(q['cores'],shape,q['masks'],max_tucker_ranks=2,max_tt_ranks=2),
 'retract':                   lambda q: utv.utv_retract(q['frame'],q['centers'],q['v'],shape,q['fm']),
 'norm':                      lambda q: __import__('t3toolbox.backend.algebra.ut3_linalg',fromlist=['x']).ut3_norm(um.ut3_apply_masks(q['cores'],shape,q['masks']),shape),
}
for name,f in F.items():
    traces=[0]
    def g(q): traces[0]+=1; return f(q)
    h=jax.jit(g)
    try:
        errs=[]
        for q in P:
            got=h(J(q)); want=f(q)
            errs.append(max([0.]+[float(np.max(np.abs(np.asarray(a,float)-np.asarray(b,float)))) if np.shape(a)==np.shape(b) else np.inf for a,b in zip(jax.tree_util.tree_leaves(got),jax.tree_util.tree_leaves(want))]))
        print('OK   %-22s programs for 3 rank patterns: %d   difference from today %.0e'%(name,traces[0],max(errs)))
    except Exception as e:
        tb=[t for t in traceback.extract_tb(e.__traceback__) if 't3toolbox' in t.filename]; l=tb[-1] if tb else None
        print('STOP %-22s %s at %s'%(name,type(e).__name__, ('%s:%d  %s'%(l.filename.split('/')[-1],l.lineno,l.line[:90])) if l else str(e)[:150]))
