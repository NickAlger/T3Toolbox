import warnings; warnings.simplefilter('ignore')
import numpy as np, t3toolbox as t
np.random.seed(0); T=t.TuckerTensorTrain; nd=np.linalg.norm; R=np.random.randn
op=dict(left_boundary=None,right_boundary=None)
x=T.randn((5,6,7),(2,3,2),(2,2,2,3)); 
n,r=x.continuation_ranks(); y=x.resize(x.shape,n,r); print('1 grow-the-ranks recipe on a wide leg: ranks',x.tt_ranks,'->',y.tt_ranks,'relative change of the tensor %.2f'%(nd(y.to_dense()-x.to_dense())/nd(x.to_dense())))
s=T.randn((5,6,7),(2,3,2),(2,2,2,1),stack_shape=(4,)); w=[R(4,N) for N in s.shape]; a=R(4,2)
got=s.apply(w,left_boundary=a); per_sample=s.apply(w,left_boundary=np.broadcast_to(a[:,None],(4,4,2))); print('2 one vector per sample, 4 samples, stack of 4: read as one per T3; equal to what was meant:',np.allclose(got,per_sample))
print('3 (x - x).norm() with the legs open: %.2f'%(x-x).norm(**op),'| x.norm() %.1f, x.norm(open) %.1f, last core after left-orthogonalizing %.1f'%(x.norm(),x.norm(**op),nd(x.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores().tt_cores[-1])))
# truncate open then close
M=T.randn((8,8,8),(3,3,3),(1,3,3,1)); E=T.randn((8,8,8),(3,3,3),(1,3,3,1)); z=1e4*M+E; z2=-1e4*M
def two(a,b): # a chain with a left leg of 2 whose slots hold a and b
    d=a+b; G=list(d.tt_cores); g=G[-1]; G[-1]=g.sum(axis=-1,keepdims=True); 
    g=G[0]; k=a.tt_ranks[0]; G[0]=np.concatenate([g[:k].sum(axis=0,keepdims=True),g[k:].sum(axis=0,keepdims=True)]); return T(d.tucker_cores,tuple(G))
c=two(z,z2); Ed=E.to_dense(); print('4 legs',c.tt_ranks,'closed with ones it is E: %.0e'%(nd(c.to_dense()-Ed)/nd(Ed)))
f=lambda q:nd(q.to_dense()-Ed)/nd(Ed)
print('   close, then truncate to rank 3: %.0e'%f(c.t3svd(max_tt_ranks=3,max_tucker_ranks=3)[0]),'| truncate with the leg open, then close: %.2f'%f(c.t3svd(max_tt_ranks=3,max_tucker_ranks=3,left_boundary=None)[0]))
# pieces of a sum
p,q=T.randn((4,5,6,3),(2,)*4,(1,3,3,3,1)),T.randn((4,5,6,3),(2,)*4,(1,3,3,3,1)); C=T.concatenate
print('5 add the pieces, then join (today: direct sum): %.0e'%(nd(C([p.segment(0,2)+q.segment(0,2),p.segment(2,4)+q.segment(2,4)]).to_dense()-p.to_dense()-q.to_dense())/nd(p.to_dense())))
b=R(4,3); 
