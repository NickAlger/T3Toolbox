"""One Tucker coordinate for a sharing group: the numbers behind ONE_COORDINATE_PER_GROUP.md. Runs as is (PYTHONPATH = the repo root)."""
import numpy as np, t3toolbox as t, t3toolbox.manifold as m
from t3toolbox.backend.algebra import sharing as sh, tv_operations as tv
np.random.seed(0); T=t.TuckerTensorTrain; M=m.MANIFOLD
rel=lambda a,b: float(np.linalg.norm(a-b)/np.linalg.norm(b))
for shape,n,r,lab in (((6,6,5),(3,3,2),(1,2,3,1),(0,0,1)),((6,5,6,6),(3,2,3,3),(1,3,4,3,1),(0,1,0,0))):
    x=T.randn(shape,n,r); d=len(shape); g=[i for i in range(d) if lab[i]==0]; k=len(g)
    x=T(tuple(x.tucker_cores[g[0]] if i in g else x.tucker_cores[i] for i in range(d)),x.tt_cores)
    Sg=m.shared(M,lab); p=Sg.base_point(x); fr=p.frame.data; c=sh.fv_shared_frame_data(fr,p.centers,sh.validate_sharing(lab,shape))
    v=Sg.randn(p); V,H=v.coordinates; print('\nshape',shape,'group',g,'| Tucker coordinate shapes in the group',[V[i].shape for i in g])
    if len({V[i].shape for i in g})==1: print('  equal in our frame? differ by',round(rel(V[g[1]],V[g[0]]),2))
    # the other frame: up cores normalized together
    UM,s,Vt,sp=c.svd_U[0],c.svd_s[0],c.svd_Vt[0],c.row_splits[0]; blocks=[UM[sp[j]:sp[j+1]] for j in range(k)]
    U2=list(fr[1]);
    for b,i in zip(blocks,g): U2[i]=np.sqrt(k)*np.einsum('aib,iq->aqb',fr[1][i],b)
    f2=(fr[0],tuple(U2),fr[2],fr[3])
    Z=sum(np.sqrt(k)*b.T@V[i] for b,i in zip(blocks,g))/k; V2=tuple(Z if i in g else V[i] for i in range(d))
    A,B=tv.tv_to_dense(fr,(V,H)),tv.tv_to_dense(f2,(V2,H)); print('  same tangent with ONE Tucker coordinate',Z.shape,':',rel(B,A))
    dot=lambda c:sum(float(np.sum(a*a)) for q in c for a in q); print('  coordinate dot / dense norm^2',dot((V2,H))/np.sum(A*A))
    print('  up cores: mean of Gram matrices - I',np.abs(sum(np.einsum('aib,ajb->ij',U2[i],U2[i]) for i in g)/k-np.eye(Z.shape[0])).max())
    # projecting an untied tangent = the mean over the group
    w=M.randn(p.frame); W,HW=w.coordinates; tied=Sg.project_tied(p,w)
    c2=[np.sqrt(k)*b.T@W[i] for b,i in zip(blocks,g)]; mean=sum(c2)/k; W2=tuple(mean if i in g else W[i] for i in range(d))
    print('  projection onto the shared tangent space = group mean:',rel(tv.tv_to_dense(f2,(W2,HW)),np.asarray(tied.to_dense())))
    print('  group spectrum',np.round(s,3))
    dbl=tv.tv_to_t3(f2,(V2,H)); print('  the T3 of the tangent (doubled ranks) has equal factors in the group:',all(np.array_equal(dbl[0][i],dbl[0][g[0]]) for i in g), rel(T(*dbl).to_dense(),A))
    old=v.to_t3(); print('  in our frame:',[B.shape for B in old.tucker_cores])
