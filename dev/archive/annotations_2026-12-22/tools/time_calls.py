import timeit,numpy as np,t3toolbox as t3t,t3toolbox.manifold as m
np.random.seed(0);M=m.MANIFOLD;T=t3t.TuckerTensorTrain;x=T.randn((10,11,12),(3,5,2),(1,3,2,1))
for lay,X in (('ragged',x),('uniform',t3t.UniformTuckerTensorTrain.from_t3(x))):
    p=M.base_point(X);u,v=M.randn(p.frame),M.randn(p.frame); C=type(u).__name__.replace('Tangent','Cotangent'); import t3toolbox.tangent_vectors as b,t3toolbox.uniform_tangent_vectors as ub
    g=(b.T3Cotangent if lay=='ragged' else ub.UT3Cotangent)(p.frame,u.coordinates)
    for n,f in (('inner',lambda:M.inner(u,v)),('riesz',lambda:M.riesz(g)),('retract',lambda:M.retract(p,v))):
        f(); k=300 if n!='retract' else 60
        print('%-8s%-8s %7.1f us'%(lay,n,min(timeit.repeat(f,number=k,repeat=7))/k*1e6))
