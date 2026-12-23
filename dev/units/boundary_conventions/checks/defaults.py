import warnings; warnings.simplefilter('ignore')
import numpy as np, t3toolbox as t
T,U,M=t.TuckerTensorTrain,t.UniformTuckerTensorTrain,t.MANIFOLD; nd=np.linalg.norm; op=dict(left_boundary=None,right_boundary=None); np.random.seed(0)
eq=lambda a,b: all(np.array_equal(x,y) for f,g in zip(a,b) for x,y in zip(f,g))
def dense(x,**k): return x.to_dense(**k)
print('legs of size 1: open against ones')
for f in (lambda z:z, U.from_t3):
    x=f(T.randn((5,6,7),(3,4,3),(1,3,3,1),stack_shape=())); y=f(T.randn((5,6,7),(3,4,3),(1,3,3,1)))
    r=[]
    a,b=x.t3svd(max_tt_ranks=2),x.t3svd(max_tt_ranks=2,**op); r.append(('t3svd',np.allclose(dense(a[0]),dense(b[0])) and np.array_equal(a[0].tt_ranks,b[0].tt_ranks)))
    r.append(('minimal ranks',all(np.array_equal(p,q) for p,q in zip(x.minimal_ranks(),x.minimal_ranks(**op))) if callable(x.minimal_ranks) else None))
    p,q=M.base_point(x),M.base_point(x,**op); r.append(('base_point',np.allclose(dense(p.to_t3() if hasattr(p,'to_t3') else p.to_ut3()),dense(q.to_t3() if hasattr(q,'to_t3') else q.to_ut3())) and all(np.array_equal(i,j) for i,j in zip((p.frame.left_ranks,p.frame.right_ranks),(q.frame.left_ranks,q.frame.right_ranks)))))
    v=M.randn(p.frame); r.append(('metric',np.isclose(M.inner(v,v),M.inner(v,v,**op)))); print('  ',type(x).__name__,r)
print('any size, the defaults proposed (keep the legs; close values with ones)')
for r0,rd in ((0,1),(1,1),(2,3),(4,1)):
    x=T.randn((5,6,7),(2,3,2),(r0,2,2,rd)); out=[]
    def go(n,f):
        try: out.append('%s %s'%(n,f()))
        except Exception as e: out.append('%s RAISES %s'%(n,str(e).split('\n')[0][:70]))
    close=lambda y: bool(np.allclose(dense(y,**op),dense(x,**op)))
    go('t3svd',lambda:(close(x.t3svd(**op)[0]),x.t3svd(**op)[0].tt_ranks)); go('grow',lambda:close(x.resize(x.shape,*x.continuation_ranks(**op)))); go('base_point',lambda:close(M.base_point(x,**op).to_t3()))
    go('to_dense(ones)',lambda:dense(x).shape); go('norm(ones)==|dense|',lambda:bool(np.isclose(x.norm(),nd(dense(x))))); w=[np.random.randn(4,N) for N in x.shape]; go('apply',lambda:x.apply(w).shape)
    print('  legs',(r0,rd),out)
x=T.randn((5,6,7),(2,3,2),(2,2,2,3)); f=M.base_point(x,**op).frame; v=M.randn(f,**op); w=[np.random.randn(4,N) for N in x.shape]; c=np.random.randn(4)
g=f.apply_transpose(w,c); print('J^T closed with ones, then the Riesz map with legs open: <riesz(g), v> = c.J v ?',np.isclose(M.inner(M.riesz(g,**op),v,**op),c@v.apply(w)))
