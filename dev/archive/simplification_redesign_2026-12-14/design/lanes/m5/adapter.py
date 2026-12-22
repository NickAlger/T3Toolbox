# Slice-1 adapter check: frame-only rows with zero cores in the carrier slots equal today's.
import numpy as np
import t3toolbox.backend.sampling.sampling_variables as sv
from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
rng = np.random.default_rng(3); np.random.seed(3)
shape=(4,5,6,3); x = t3_corewise_randn(shape,(2,3,2,2),(1,2,3,2,1))
(D,U,L,R), (Vc, Hc) = t3_orthogonal_representations(x); d=len(D)
Lz = tuple(L[:-1]) + (np.zeros(L[-1].shape),); Rz = (np.zeros(R[0].shape),) + tuple(R[1:])
V=[rng.standard_normal((u.shape[1],n)) for u,n in zip(U,shape)]
H=[rng.standard_normal((L[i].shape[0],D[i].shape[0],R[i].shape[2])) for i in range(d)]
for kind in ('probe','apply','entries'):
    if kind=='entries': s=tuple(rng.integers(0,n,size=(5,)) for n in shape); c=rng.standard_normal((5,))
    else:
        s=[rng.standard_normal((5,n)) for n in shape]
        c=[rng.standard_normal((5,n)) for n in shape] if kind=='probe' else rng.standard_normal((5,))
    want=('xi','mu','nu','eta','xi_U_dot','mu_R_dot','nu_L_dot','eta_D_dot','Jp','Jp_norm_sq')
    a=sv.sampling_variables(kind,(D,U,L,R),s,want,variations=(V,H))
    b=sv.sampling_variables(kind,(D,U,Lz,Rz),s,want,variations=(V,H))
    out=[]
    for n,p,q in zip(want,a,b):
        if n=='mu': p,q=p[:d],q[:d]
        if n=='nu': p,q=p[1:],q[1:]
        P=p if isinstance(p,tuple) else (p,); Q=q if isinstance(q,tuple) else (q,)
        out.append((n, all(np.array_equal(u,v) for u,v in zip(P,Q))))
    held=sv.HeldVariables(JtJp_seed=c)
    ja=sv.sampling_variables(kind,(D,U,L,R),s,('JtJp',),held=held)[0]
    jb=sv.sampling_variables(kind,(D,U,Lz,Rz),s,('JtJp',),held=held)[0]
    out.append(('JtJp', all(np.array_equal(u,v) for u,v in zip(ja[0]+ja[1], jb[0]+jb[1]))))
    print(kind, out)
