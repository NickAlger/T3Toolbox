import numpy as np
import t3toolbox.backend.sampling.sampling_variables as sv
from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
np.random.seed(1); rng = np.random.default_rng(1)
shape=(4,5,6,3); x = t3_corewise_randn(shape,(2,3,2,2),(1,2,3,2,1))
frame, (Vc, Hc) = t3_orthogonal_representations(x)
D,U,L,R = (list(s) for s in frame); d=len(D)
print('L[d-1]==Hc[d-1]', np.array_equal(L[-1],Hc[-1]), ' R[0]==Hc[0]', np.array_equal(R[0],Hc[0]))
print('boundary sizes: L[0] left', L[0].shape[0], 'L[-1] right', L[-1].shape[-1], 'R[0] left', R[0].shape[0], 'R[-1] right', R[-1].shape[-1])
V=[rng.standard_normal((u.shape[1],n)) for u,n in zip(U,shape)]
H=[rng.standard_normal((L[i].shape[0],D[i].shape[0],R[i].shape[2])) for i in range(d)]
Dd=[rng.standard_normal(b.shape) for b in D]; Ld=[rng.standard_normal(g.shape) for g in L]
def run(kind, frame, want, Vc_):
    if kind=='entries':
        s=tuple(rng2.integers(0,n,size=(5,)) for n in shape); y=rng2.standard_normal((5,))
    else:
        s=[rng2.standard_normal((5,n)) for n in shape]
        y=[rng2.standard_normal((5,n)) for n in shape] if kind=='probe' else rng2.standard_normal((5,))
    return sv.sampling_variables(kind, frame, s, want, y=y, variations=(V,H), core_directions=(Dd,Ld), Vc=Vc_)
def leaves(v):
    if isinstance(v,(tuple,list)): return [l for x in v for l in leaves(x)]
    return [v]
for kind in ('probe','apply','entries'):
    names=[n for n in sv._names(kind,'_manifold') if n!='w']
    print('=====',kind)
    for withVc in (True, False):
        for which in ('L', 'R'):
            F2=[list(s) for s in (D,U,L,R)]
            if which=='L': F2[2][-1]=F2[2][-1]+rng.standard_normal(L[-1].shape)
            else: F2[3][0]=F2[3][0]+rng.standard_normal(R[0].shape)
            changed=[]
            for n in names:
                # want each alone, with the other route facts
                global rng2
                rng2=np.random.default_rng(7); a=run(kind,tuple(D for D in (D,U,L,R)),(n,),Vc if withVc else None)[0]
                rng2=np.random.default_rng(7); b=run(kind,tuple(tuple(s) for s in F2),(n,),Vc if withVc else None)[0]
                if isinstance(a,(tuple,list)) and n not in ('g','JtJp','Kp'):
                    idx=[i for i,(p,q) in enumerate(zip(a,b)) if not np.allclose(p,q,atol=1e-12)]
                    if idx: changed.append(f'{n}{idx}')
                else:
                    if not all(np.allclose(p,q,atol=1e-12) for p,q in zip(leaves(a),leaves(b))): changed.append(n)
            print(f' Vc={withVc!s:5s} perturb carrier {which}: changes ->', ', '.join(changed))
