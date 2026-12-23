"""The messages need no orthonormal frame; z and g of apply and entries in pieces need centers consistent with it. (PYTHONPATH: repo and tests.)"""
import numpy as np, test_sampling_messages as T
import t3toolbox.backend.algebra.fv_operations as fvo
rng=np.random.default_rng(1)
def err(case,name,kw):
    t=T.TestTwoPiecesAreTheWhole(); w,=case.ask(slice(0,T.D),(name,),**kw); a,b=t.pieces(case,name,kw)
    if name in('g','JtJp'): got,ref=[tuple(p)+tuple(q) for p,q in zip(a,b)],[tuple(p) for p in w]
    elif case.kind=='probe': got,ref=tuple(a)+tuple(b),tuple(w)
    else: got,ref=a,w
    x,y=T.flat(got),T.flat(ref); return np.linalg.norm(x-y)/np.linalg.norm(y)
def regauge(case):      # other bases on every inner bond and Tucker edge: the same point, no store orthonormal
    D,U,L,R=map(list,case.stores); V,H=map(list,case.centers); d=T.D; inv=np.linalg.inv
    A=[np.eye(L[0].shape[0])]+[rng.standard_normal((L[i].shape[2],)*2) for i in range(d-1)]+[np.eye(L[-1].shape[2])]
    B=[np.eye(R[0].shape[0])]+[rng.standard_normal((R[i].shape[2],)*2) for i in range(d-1)]+[np.eye(R[-1].shape[2])]
    P=[rng.standard_normal((D[i].shape[0],)*2) for i in range(d)]; Q=[rng.standard_normal((U[i].shape[1],)*2) for i in range(d)]
    e=lambda l,G,t,r:np.einsum('ab,bic,ij,cd->ajd',l,G,t,r)
    # L in the A bases, R in the B bases; D -> P D; U -> its Tucker leg by Q
    L=[e(inv(A[i]),L[i],inv(P[i]),A[i+1]) for i in range(d)]; R=[e(B[i],R[i],inv(P[i]),inv(B[i+1])) for i in range(d)]
    H=[e(inv(A[i]),H[i],inv(P[i]),inv(B[i+1])) for i in range(d)]; U=[e(inv(A[i]),U[i],inv(Q[i]),inv(B[i+1])) for i in range(d)]
    case.stores=(tuple(P[i]@D[i] for i in range(d)),tuple(U),tuple(L),tuple(R)); case.centers=(tuple(Q[i]@V[i] for i in range(d)),tuple(H))
def noise(case):
    case.stores=tuple(tuple(rng.standard_normal(a.shape) for a in s) for s in case.stores); case.centers=tuple(tuple(rng.standard_normal(a.shape) for a in s) for s in case.centers)
for how,f in (('orthonormal',lambda c:None),('other bases, same point',regauge),('all stores and centers random',noise)):
    for kind in ('probe','apply'):
        c=T.Case(kind,'manifold',(),(),False); f(c)
        L=c.stores[2][0]; o=np.linalg.norm(np.einsum('aib,aic->bc',L,L)-np.eye(L.shape[2]))
        print('%-30s %-6s |L^T L - 1| = %.0e  '%(how,kind,o),'  '.join('%s %.0e'%(n,err(c,n,k)) for n,k in (('Jp',{}),('JtJp',{}),('z',dict(y=True)),('g',dict(y=True)))))
