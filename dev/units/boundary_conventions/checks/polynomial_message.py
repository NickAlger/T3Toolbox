"""One rule for every message: a polynomial in e1 (cores move along dG) and e2 (inputs move along the seed c), e1^2 = e2^2 = 0.
coefficients: 00 plain, 10 dot, 01 tilde, 11 tilde-dot. Probe map P_i(G) = the chain applied to w in all modes but i."""
import numpy as np
rng=np.random.default_rng(0); R=lambda *s:rng.standard_normal(s); E=np.einsum; nd=np.linalg.norm
N=[3,4,3,2,4]; r=[2,3,4,3,2,3]; d=5; k=2; G=[R(r[i],N[i],r[i+1]) for i in range(d)]; dG=[R(*g.shape) for g in G]; w=[R(n) for n in N]; c=[R(n) for n in N]; a,b=R(2),R(3)
rep=lambda n,x,y: print('%-86s %.1e'%(n,nd(x-y)/max(1,nd(y))))
def mul(f,x,y):                                       # product of two polynomials, coefficient by coefficient
    z={}
    for (i,j),u in x.items():
        for (p,q),v in y.items():
            if i+p<2 and j+q<2: z[i+p,j+q]=z.get((i+p,j+q),0)+f(u,v)
    return z
GG=[{(0,0):g,(1,0):h} for g,h in zip(G,dG)]; WW=[{(0,0):u,(0,1):v} for u,v in zip(w,c)]
site=lambda g,u: mul(lambda A,x:E('anb,n->ab',A,x),g,u)
def left(m,gs,ws):
    out=[m]
    for g,u in zip(gs,ws): out.append(mul(lambda x,M:x@M,out[-1],site(g,u)))
    return out
def right(m,gs,ws):
    out=[m]
    for g,u in zip(gs[::-1],ws[::-1]): out.append(mul(lambda M,x:M@x,site(g,u),out[-1]))
    return out[::-1]
def blocks(mu,nu,ws): return [mul(lambda x,y:np.multiply.outer(x,y),mul(lambda x,u:np.multiply.outer(x,u),mu[i],ws[i]),nu[i+1]) for i in range(len(ws))]
A,B={(0,0):a},{(0,0):b}
mu,nu=left(A,GG,WW),right(B,GG,WW); bl=blocks(mu,nu,WW)
def probe(G):
    def ch(i):
        x=a
        for j in range(i): x=x@E('anb,n->ab',G[j],w[j])
        y=b
        for j in range(d-1,i,-1): y=E('anb,n->ab',G[j],w[j])@y
        return E('a,anb,b->n',x,G[i],y)
    return [ch(i) for i in range(d)]
phi=lambda G:sum(p@u for p,u in zip(probe(G),c))      # <c, probe(G)>: its gradient is J^T c, its Hessian along dG the curvature term
def grad(G,e=1e-5):
    out=[]
    for i in range(d):
        g=np.zeros_like(G[i])
        for ix in np.ndindex(*g.shape):
            H=[x.copy() for x in G]; H[i][ix]+=e; hi=phi(H); H[i][ix]-=2*e; g[ix]=(hi-phi(H))/(2*e)
        out.append(g)
    return out
fl=lambda L:np.concatenate([np.ravel(x) for x in L])
rep('probe J^T c  = the 01 (tilde) coefficient of the blocks',fl([z[0,1] for z in bl]),fl(grad(G)))
t=1e-4; H=(fl(grad([g+t*h for g,h in zip(G,dG)]))-fl(grad([g-t*h for g,h in zip(G,dG)])))/(2*t)
rep('exact curvature of the probe misfit along dG = the 11 (tilde-dot) coefficient',fl([z[1,1] for z in bl]),H)
rep('apply J p = the 10 (dot) coefficient of the value',np.array(mu[-1][1,0]@b),np.array(sum((lambda K:np.linalg.multi_dot([a]+[E('anb,n->ab',x,u) for x,u in zip(K,w)]+[b]))(G[:i]+[dG[i]]+G[i+1:]) for i in range(d))))
m1,n2=left(A,GG[:k],WW[:k]),right(B,GG[k:],WW[k:]); m2,n1=left(m1[-1],GG[k:],WW[k:]),right(n2[0],GG[:k],WW[:k])
pcs=blocks(m1,n1,WW[:k])+blocks(m2,n2,WW[k:])
for q in ((0,0),(1,0),(0,1),(1,1)): rep('two pieces, exchanging one polynomial message each way: coefficient %d%d'%q,fl([z[q] for z in pcs]),fl([z[q] for z in bl]))
