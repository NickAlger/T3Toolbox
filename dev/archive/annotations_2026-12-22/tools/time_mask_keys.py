import timeit,numpy as np,t3toolbox as t3t,t3toolbox.manifold as m,t3toolbox.backend.algebra.ut3_linalg as l,t3toolbox.backend.algebra.utv_operations as o
from t3toolbox.backend.base.type_patterns import match_types
np.random.seed(0);T=t3t.TuckerTensorTrain;U=t3t.UniformTuckerTensorTrain;M=m.MANIFOLD
us=lambda f,k=2000:min(timeit.repeat(f,number=k,repeat=7))/k*1e6
for d,n,C in ((3,5,()),(10,20,()),(5,10,(32,))):
    X=U.from_t3(T.randn((25,)*d,(n,)*d,(1,)+(n,)*(d-1)+(1,),stack_shape=C)); F=M.base_point(X).frame; v=M.randn(F); w=M.randn(F); ms=F.masks.data; f=m.ManifoldGeometry.inner; loc=dict(self=M,u=v,v=w,left_boundary='ones',right_boundary='ones')
    match_types(f,loc)
    print('d=%d n=%d C=%s'%(d,n,C),'| four masks: %d bytes'%sum(x.nbytes for x in ms))
    print('   match_types today (remembered)      %6.1f us'%us(lambda:match_types(f,loc)))
    print('   masks to bytes and hash, raw arrays  %6.1f us'%us(lambda:hash(tuple(x.tobytes() for x in ms))))
    print('   the holder\'s key, already made       %6.1f us'%us(lambda:hash(F.masks)))
    print('   compare two sets of masks            %6.1f us'%us(lambda:all(np.array_equal(a,b) for a,b in zip(ms,ms))))
    print('   the whole call, MANIFOLD.inner       %6.0f us'%us(lambda:M.inner(v,w),60))
