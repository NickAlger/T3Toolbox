"""Pieces and messages, in plain numpy: nothing of the library. A chain is a list of site matrices-of-tensors. TT cores only (a Tucker core is absorbed)."""
import numpy as np
rng=np.random.default_rng(0); R=lambda *s:rng.standard_normal(s); E=np.einsum; nd=np.linalg.norm
N=[3,4,3,2,4,3]; r=[2,3,4,3,3,2,3]; d=6; k=3                       # wide legs 2 and 3; cut at bond 3
def dense(G):                                                       # element of A x V x B
    T=np.eye(G[0].shape[0]) if G else None
    for g in G: T=np.tensordot(T,g,(-1,0))
    return T
rep=lambda n,a,b: print('%-74s %.1e'%(n,nd(np.asarray(a)-np.asarray(b))/max(1,nd(b))))
x=[R(r[i],N[i],r[i+1]) for i in range(d)]; y=[R(r[i],N[i],r[i+1]) for i in range(d)]
a,b=R(r[0]),R(r[d]); X,Y=dense(x),dense(y)
rep('joining: T(x1 x2) = T(x1) T(x2)',np.tensordot(dense(x[:k]),dense(x[k:]),(-1,0)),X)
# inner: the message is a matrix leg_x x leg_y
def zip_(M,x,y):
    for g,h in zip(x,y): M=E('ab,anc,bnd->cd',M,g,h)
    return M
rep('inner open, by pieces, message I -> M -> trace',np.trace(zip_(zip_(np.eye(2),x[:k],y[:k]),x[k:],y[k:])),np.sum(X*Y))
a2,b2=R(2),R(3); cl=lambda T,a,b:np.tensordot(np.tensordot(a,T,(0,0)),b,(-1,0))
rep('inner, x closed with (a,b), y with (a2,b2): start a a2^T, end b b2^T',np.sum(zip_(np.outer(a,a2),x,y)*np.outer(b,b2)),np.sum(cl(X,a,b)*cl(Y,a2,b2)))
# two sums
def shared_sum(x,y):
    out=[]
    for i,(g,h) in enumerate(zip(x,y)):
        A,B=g.shape,h.shape; z=np.zeros((A[0]+B[0],A[1],A[2]+B[2])); z[:A[0],:,:A[2]]=g; z[A[0]:,:,A[2]:]=h
        if i==0: z=z[:A[0]]+z[A[0]:]
        if i==len(x)-1: z=z[:,:,:A[2]]+z[:,:,A[2]:]
        out.append(z)
    return out
def direct_sum(x,y):
    out=[]
    for g,h in zip(x,y):
        A,B=g.shape,h.shape; z=np.zeros((A[0]+B[0],A[1],A[2]+B[2])); z[:A[0],:,:A[2]]=g; z[A[0]:,:,A[2]:]=h; out.append(z)
    return out
rep('sum with shared legs: T = T(x)+T(y), legs keep their size',dense(shared_sum(x,y)),X+Y)
one=np.ones; D=dense(direct_sum(x,y))
rep('direct sum closed with ones = sum of the closings',cl(D,one(4),one(6)),cl(X,one(2),one(3))+cl(Y,one(2),one(3)))
rep('pieces of a direct sum are direct sums of pieces, and join to it',dense(direct_sum(x[:k],y[:k])+direct_sum(x[k:],y[k:])),D)
# tangent over dual numbers: messages (plain, dot)
dx=[R(*g.shape) for g in x]
def dot_dense(x,dx): return sum(dense(x[:i]+[dx[i]]+x[i+1:]) for i in range(len(x)))
def push(m,x,dx):                                                   # left message (m, mdot), over a dense tail of modes
    p,q=m
    for g,h in zip(x,dx): p,q=np.tensordot(p,g,(-1,0)),np.tensordot(q,g,(-1,0))+np.tensordot(p,h,(-1,0))
    return p,q
adot=R(2); bdot=R(3)
p,q=push(push((a,0*a),x[:k],dx[:k]),x[k:],dx[k:])
rep('tangent with constant boundary vectors, by pieces, message (m, mdot)',np.tensordot(q,b,(-1,0)),cl(dot_dense(x,dx),a,b))
p,q=push((a,adot),x,dx); whole=np.tensordot(q,b,(-1,0))+np.tensordot(p,bdot,(-1,0)); eps=1e-6
f=lambda t:cl(dense([g+t*h for g,h in zip(x,dx)]),a+t*adot,b+t*bdot)
rep('... and in a moving environment: against a finite difference',whole,(f(eps)-f(-eps))/(2*eps))
# frame: L, R stores; a piece has two left legs
def frames(x):
    L=[];g=x[0]
    for i in range(len(x)-1):
        s=g.shape; Q,Z=np.linalg.qr(g.reshape(-1,s[2])); L.append(Q.reshape(s[0],s[1],-1)); g=np.tensordot(Z,x[i+1],(1,0))
    s=g.shape; Q,Z=np.linalg.qr(g.reshape(-1,s[2])); L.append(Q.reshape(s[0],s[1],-1))
    Rr=[None]*len(x); g=x[-1]
    for i in range(len(x)-1,-1,-1):
        s=g.shape; Q,Z=np.linalg.qr(g.reshape(s[0],-1).T); Rr[i]=Q.T.reshape(-1,s[1],s[2]); 
        if i: g=np.tensordot(x[i-1],Z.T,(2,0))
    return L,Rr
L,Rr=frames(x); H=[R(L[i].shape[0],N[i],Rr[i].shape[2]) for i in range(d)]
tan=lambda L,H,Rr: sum(dense(L[:i]+[H[i]]+Rr[i+1:]) for i in range(len(H)))
def fpush(m,L,H,Rr):                                                # grade 0 in the L leg, grade 1 in the R leg
    p,q=m
    for l,h,g in zip(L,H,Rr): p,q=np.tensordot(p,l,(-1,0)),(0 if q is None else np.tensordot(q,g,(-1,0)))+np.tensordot(p,h,(-1,0))
    return p,q
s=slice; P1=fpush((np.eye(2),None),L[:k],H[:k],Rr[:k]); P2=fpush(P1,L[k:],H[k:],Rr[k:])
rep('tangent at a frame by pieces: grade 0 on the L leg, grade 1 on the R leg',P2[1],tan(L,H,Rr))
# gauge: the projection passes a matrix rL x rR to the right
def gauge(X,L,H,Rr,last):
    out=[]
    for i,(l,h,g) in enumerate(zip(L,H,Rr)):
        h=h+np.tensordot(X,g,(1,0)); 
        if last and i==len(L)-1: X=None
        else: X=E('anb,anc->bc',l,h); h=h-np.tensordot(l,X,(2,0))
        out.append(h)
    return out,X
X0=np.zeros((2,Rr[0].shape[0])); Hg,_=gauge(X0,L,H,Rr,True); H1,Xm=gauge(X0,L[:k],H[:k],Rr[:k],False); H2,_=gauge(Xm,L[k:],H[k:],Rr[k:],True)
rep('gauge by pieces, message X (rL x rR)',np.concatenate([h.ravel() for h in H1+H2]),np.concatenate([h.ravel() for h in Hg]))
rep('gauging keeps the tangent',tan(L,Hg,Rr),tan(L,H,Rr))
rep('metric: <v,v> = sum over the pieces of the coordinate dots (gauged)',sum(np.sum(h*h) for h in H1)+sum(np.sum(h*h) for h in H2),np.sum(tan(L,H,Rr)**2))
v1=np.sum(cl(tan(L,Hg,Rr),a/nd(a),b/nd(b))**2); print('closing a wide leg with a unit vector: tensor norm^2 / coordinate norm^2 = %.3f (not 1: not an isometry)'%(v1/sum(np.sum(h*h) for h in Hg)))
# sampling
w=[R(5,n) for n in N]; ones=np.ones((5,1))
def mu(m,x,w):
    for g,u in zip(x,w): m=E('wa,anb,wn->wb',m,g,u)
    return m
A=np.broadcast_to(a,(5,2)); val=mu(mu(A,x[:k],w[:k]),x[k:],w[k:])@b
rep('apply by pieces: the message has one vector per sample',val,E('...abcdef,wa,wb,wc,wd,we,wf->w',cl(X,a,b),*w,optimize=True))
# J^T by pieces: blocks from the plain messages of both sides
c=R(5); nuR=E('wa->wa',mu(np.broadcast_to(b,(5,3)),[g.transpose(2,1,0) for g in x[:k-1:-1]],w[:k-1:-1])); 
def JT(m,x,w,n,c):
    ms=[m]; 
    for g,u in zip(x,w): ms.append(E('wa,anb,wn->wb',ms[-1],g,u))
    out=[None]*len(x)
    for i in range(len(x)-1,-1,-1): out[i]=E('w,wa,wn,wb->anb',c,ms[i],w[i],n); n=E('anb,wn,wb->wa',x[i],w[i],n)
    return out
full=JT(A,x,w,np.broadcast_to(b,(5,3)),c); pcs=JT(A,x[:k],w[:k],nuR,c)+JT(mu(A,x[:k],w[:k]),x[k:],w[k:],np.broadcast_to(b,(5,3)),c)
rep('J^T by pieces: each needs the two plain messages, and c',np.concatenate([g.ravel() for g in pcs]),np.concatenate([g.ravel() for g in full]))
# SVD truncation of a piece is optimal only in its environment
def best(M,rk): U,S,V=np.linalg.svd(M,full_matrices=False); return (U[:,:rk]*S[:rk])@V[:rk]
P,Q=dense(x[:k]).reshape(-1,3),dense(x[k:]).reshape(3,-1); T=P@Q
Uq,_=np.linalg.qr(Q.T); C=P@(Q@Uq)
print('truncating the cut to rank 1: best %.4f; the piece alone %.4f; the piece with the message R of its environment %.4f'%(nd(best(T,1)-T)/nd(T),nd(best(P,1)@Q-T)/nd(T),nd(best(C,1)@Uq.T-T)/nd(T)))
