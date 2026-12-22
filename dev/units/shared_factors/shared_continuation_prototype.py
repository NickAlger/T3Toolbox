"""Rank continuation on a target symmetric in its first three modes. One dense Gauss-Newton with backtracking for all; only the tangent space differs."""
import sys, numpy as np, itertools, t3toolbox as t, t3toolbox.manifold as m
from t3toolbox.backend.algebra import sharing as sh, tv_operations as tv
T=t.TuckerTensorTrain; lab=(0,0,0,1); g=[0,1,2]; k=3; shape=(9,9,9,3); d=4; S=m.shared(m.MANIFOLD,lab)
def columns(frame,V,H,tiedV):            # dense images of the coordinate basis; tiedV: one V for the group
    out=[]; zero=([np.zeros_like(a) for a in V],[np.zeros_like(a) for a in H])
    D,U,L,R=frame
    def left(i):
        E=np.ones((1,1))
        for j in range(i): E=np.einsum('...a,aib,ix->...xb',E,L[j],D[j])
        return E.reshape(-1,E.shape[-1])
    def right(i):
        E=np.ones((1,1))
        for j in range(d-1,i,-1): E=np.einsum('aib,ix,b...->ax...',R[j],D[j],E)
        return E.reshape(E.shape[0],-1)
    mats=[]
    for i in range(d):
        A,B=left(i),right(i); N=shape[i]; full=lambda X:X.reshape((-1,)+shape)
        mats.append(('V',i,np.einsum('pa,ajb,bq,xy->jypxq',A,U[i],B,np.eye(N)).reshape(-1,A.shape[0]*N*B.shape[1])))
        mats.append(('H',i,np.einsum('pa,jx,bq->ajbpxq',A,D[i],B).reshape(-1,A.shape[0]*N*B.shape[1])))
    J=[M for f,i,M in mats if f=='H' or not (tiedV and i in g)]
    if tiedV: J.append(sum(M for f,i,M in mats if f=='V' and i in g))
    return np.concatenate(J).T
def space(kind,x):
    if kind=='unshared': p=m.MANIFOLD.base_point(x); f=p.frame.data; J=columns(f,*p.centers,False)
    else:
        p=S.base_point(x); f=p.frame.data; c=sh.fv_shared_frame_data(f,p.centers,((0,1,2),(3,))); sp=c.row_splits[0]
        Q=c.svd_U[0]; U=list(f[1])
        if kind=='shared today': Q=Q*(c.svd_s[0]>1e-10*c.svd_s[0][0])     # directions V_i = S_i^T Ddot only
        for j,i in enumerate(g): U[i]=np.sqrt(k)*np.einsum('aib,iq->aqb',f[1][i],Q[sp[j]:sp[j+1]])
        J=columns((f[0],U,f[2],f[3]),*p.centers,True)
    W,s,_=np.linalg.svd(J,full_matrices=False); return W[:,s>1e-9*s[0]]
def rounding(kind,D,n,r):
    y=T.t3svd_dense(D)[0]
    return y.t3svd(max_tucker_ranks=n,max_tt_ranks=r)[0] if kind=='unshared' else y.share(lab,max_tucker_ranks=n,max_tt_ranks=r)
def run(seed,npts,noise,levels,steps):
    rng=np.random.default_rng(seed); np.random.seed(seed); a=np.linalg.qr(rng.standard_normal((9,6)))[0].T; b=rng.standard_normal((6,3))
    C=rng.standard_normal((6,)*3+(6,)); C=sum(C.transpose(q+(3,)) for q in itertools.permutations(range(3))); w=.45**np.arange(6)
    D=np.einsum('ijkl,ix,jy,kz,lw,i,j,k->xyzw',C,a,a,a,b,w,w,w); D/=np.linalg.norm(D)
    ww=[rng.standard_normal((npts,N)) for N in shape]; A=np.einsum('sx,sy,sz,sw->sxyzw',*ww).reshape(npts,-1); y=A@D.ravel(); y=y+noise*np.linalg.norm(y)/np.sqrt(npts)*rng.standard_normal(npts)
    out={}
    for kind in ('unshared','shared today','shared, new frame'):
        x=None; hist=[]
        for n1,r1 in levels:
            n=(n1,)*3+(min(n1,3),); r=(1,)+r1+(1,)
            if x is None:
                rng2=np.random.default_rng(99); B=rng2.standard_normal((n1,9)); x=T((B,B,B,rng2.standard_normal((n[3],3))),tuple(rng2.standard_normal((r[i],n[i],r[i+1])) for i in range(d)))
                x=x*(1e-2/float(x.norm())); 
            else: x=x.resize(shape,n,r,sharing=None if kind=='unshared' else lab)
            for it in range(steps):
                X=x.to_dense().ravel(); W=space(kind,x); res=A@X-y; f=res@res
                p=W@np.linalg.lstsq(A@W,-res,rcond=1e-8)[0]; al=1.
                while al>1e-4:
                    z=rounding(kind,(X+al*p).reshape(shape),n,r); q=A@z.to_dense().ravel()-y
                    if q@q<f*(1-1e-4*al): x=z; break
                    al/=2
                else: break
            E=x.to_dense(); hist.append((np.linalg.norm(A@E.ravel()-y)/np.linalg.norm(y),np.linalg.norm(E-D)))
        out[kind]=hist
    return out
if __name__=='__main__':
    seed=int(sys.argv[1]); npts=int(sys.argv[2]); steps=int(sys.argv[3]); levels=[(1,(1,1,1)),(2,(2,2,2)),(3,(3,3,3)),(4,(4,4,3))]
    o=run(seed,npts,1e-3,levels,steps); print(f'seed {seed} data {npts} steps {steps}')
    for kd,h in o.items(): print('  %-18s'%kd,' '.join('%.3f/%.3f'%q for q in h))
