import numpy as np
rng=np.random.default_rng(1); R=lambda *s:rng.standard_normal(s); E=np.einsum; nd=np.linalg.norm
rep=lambda n,a,b: print('%-84s %.1e'%(n,nd(np.asarray(a)-np.asarray(b))/max(1,nd(b))))
def dense(G):
    T=np.eye(G[0].shape[0])
    for g in G: T=np.tensordot(T,g,(-1,0))
    return T
N=[3,4,2]; x=[R(2,3,3),R(3,4,2),R(2,2,3)]; y=[R(2,3,2),R(2,4,4),R(4,2,3)]
# product with shared legs
def prod(x,y,share):
    out=[E('anb,cnd->acnbd',g,h) for g,h in zip(x,y)]
    if share: out[0]=E('aanbd->anbd',out[0]); out[-1]=E('...nbb->...nb',out[-1])
    o=[]
    for i,g in enumerate(out):
        s=g.shape; l=1 if (share and i==0) else 2; o.append(g.reshape((int(np.prod(s[:l])),s[l],-1)))
    return o
rep('product with shared legs: T(x)*T(y) entry by entry, legs keep their size',dense(prod(x,y,True)),dense(x)*dense(y))
# padded: a stack of two chains whose legs have 1 and 3 real slots, in width 4, with a gap
r=4; masks=np.array([[0,1,0,0],[1,0,1,1]],bool); parts=[R(1,5),R(3,5)]                # first cores with the mode and bond folded
P=np.full((2,r,5),np.nan)
for s in range(2): P[s][masks[s]]=parts[s]
env=R(2,r)                                                                              # one vector in the slots of the leg
got=E('sr,srk->sk',np.where(masks,env,0),np.where(masks[...,None],P,0))
rep('a closing vector given in the slots of the leg: leg lengths may differ over a stack',got,np.array([env[s][masks[s]]@parts[s] for s in range(2)]))
print('   ... given by real length instead: one array of shape (stack, k) needs one k; here k = 1 and 3: no such array')
op=np.where(masks[...,None],P,0); print('   ... an open result keeps the leg in its slots, shape',op.shape,'with the mask of the leg; no compacting, no common length')
# environments per grade and stack: K tangents at C points, left part varies with K
C,K=2,3; a=R(C,2); ad=R(K,C,2); G=R(C,2,4,3); dG=R(K,C,2,4,3)
m=E('ca,canb->cnb',a,G); md=E('kca,canb->kcnb',ad,G)+E('ca,kcanb->kcnb',a,dG); print('   tangent messages: plain has the stack C',m.shape[:1],', dot has K+C',md.shape[:2])
# transposes of a piece send something back
W=6; mu=R(W,2); w=R(W,4); g=R(2,4,3); dg=R(2,4,3); mud=R(W,2); cb=R(W,3)
out=E('wa,anb,wn->wb',mud,g,w)+E('wa,anb,wn->wb',mu,dg,w)
rep('adjoint of a piece: (cores, message) -> message has adjoint message -> (blocks, message)',np.sum(out*cb),np.sum(E('wa,wn,wb->anb',mu,w,cb)*dg)+np.sum(E('anb,wn,wb->wa',g,w,cb)*mud))
# metric needs an isometric environment, as a matrix condition
Q,_=np.linalg.qr(R(5,2)); X=R(2,7); print('norm in an environment: |QX|/|X| with Q isometric %.6f ; with a unit vector %.3f ; Gram matrix route %.1e'%(nd(Q@X)/nd(X),nd(np.array([.6,.8])@X)/nd(X),abs(np.trace(X.T@(np.outer([.6,.8],[.6,.8]))@X)-nd(np.array([.6,.8])@X)**2)))
# no sites: the unit of joining
rep('a chain of no sites is the identity on its leg: joining it changes nothing',np.tensordot(np.eye(2),dense(x),(-1,0)),dense(x))
# rounding a direct sum after cutting vs shared
