"""The shared manifold from its definition against the geometry: dimension, projection, gradient, retraction, exact Hessian."""
import numpy as np, t3toolbox as t, t3toolbox.manifold as m, t3toolbox.fitting as ft
T=t.TuckerTensorTrain; np.random.seed(0)
rel=lambda a,b: float(np.linalg.norm(a-b)/np.linalg.norm(b))
shape,n,r,lab=(5,5,5,4),(2,2,2,3),(1,2,4,3,1),(0,0,0,1); N,k=5,3
x=T.randn(shape,n,r); x=T((x.tucker_cores[0],)*3+(x.tucker_cores[3],),x.tt_cores)
def dense(B,B3,G): return np.einsum('ax,by,cz,dw,iaj,jbk,kcl,ldm->xyzw',B,B,B,B3,*G)
par=[x.tucker_cores[0],x.tucker_cores[3],*x.tt_cores]; f=lambda q:dense(q[0],q[1],q[2:])
J=[]
for a in range(len(par)):                      # the tensor is a polynomial of degree <= 3 in each: central difference with Richardson
    for i in np.ndindex(par[a].shape):
        def at(h):
            q=[p.copy() for p in par]; q[a][i]+=h; return f(q)
        h=.5; d1=(at(h)-at(-h))/(2*h); d2=(at(h/2)-at(-h/2))/h; J.append(((4*d2-d1)/3).ravel())
J=np.array(J).T; U,s,_=np.linalg.svd(J,full_matrices=False); dim=int((s>1e-9*s[0]).sum()); Q=U[:,:dim]
S=m.shared(m.MANIFOLD,lab); p=S.base_point(x); print('dimension: by definition',dim,'| library',m.manifold_dim((shape,n,r),sharing=lab),'| unshared',m.manifold_dim((shape,n,r)))
Z=np.random.randn(*shape); print('projection onto the tangent space:',rel(np.asarray(S.project_ambient(p,Z).to_dense()).ravel(),Q@(Q.T@Z.ravel())))
ww=[np.random.randn(60,M) for M in shape]; y=np.random.randn(60); b=ft.ApplyBatch((),ww,y)
A=np.einsum('sx,sy,sz,sw->sxyzw',*ww).reshape(60,-1); X=f(par).ravel(); g=A.T@(A@X-y)
lm=ft.local_model(S,b,x); gr=S.riesz(p,lm.gradient) if False else None
G=np.asarray(lm.riemannian_gradient.to_dense()).ravel() if hasattr(lm,'riemannian_gradient') else None
if G is None: print([a for a in dir(lm) if not a.startswith('_')])
else: print('Riemannian gradient:',rel(G,Q@(Q.T@g)))
v=S.randn(p); v=v*(1/float(S.norm(p,v)) if False else 1/np.linalg.norm(v.to_dense())); V=np.asarray(v.to_dense()).ravel()
scale=np.linalg.norm(X)
for h in (1e-1,1e-2,1e-3):
    y2=S.retract(p,v*(h*scale)); same=max(np.abs(y2.tucker_cores[i]-y2.tucker_cores[0]).max() for i in (1,2)); print('retraction, step',h,': error / step^2 =',round(np.linalg.norm(np.asarray(y2.to_dense()).ravel()-X-h*scale*V)/(h*h*scale),3),'factors differ by',same,'ranks',y2.ranks)
# exact Hessian against second derivative along the retraction
lx=ft.local_model(S,b,x,hessian='exact'); obj=lambda h: 0.5*np.sum((A@np.asarray(S.retract(p,v*h).to_dense()).ravel()-y)**2)
h=1e-3*scale; print('exact Hessian <Hv,v>:',rel(np.array(float(lx.quadratic(v))) if hasattr(lx,'quadratic') else np.nan,np.array((obj(h)-2*obj(0)+obj(-h))/h**2)))
G=np.asarray(S.riesz(p,lm.gradient).to_dense()).ravel(); print('Riemannian gradient against the projected dense gradient:',rel(G,Q@(Q.T@g)))
