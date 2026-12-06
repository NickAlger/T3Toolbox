import sys, warnings; warnings.simplefilter('ignore')
import numpy as np, t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m, t3toolbox.manifold as man, t3toolbox.optimizers as opt
np.random.seed(7); shape=(4,5,6)
A=t3.TuckerTensorTrain.randn(shape,(2,2,2),(1,2,2,1)); Ad=A.to_dense(); x0=t3.TuckerTensorTrain.randn(shape,(2,2,2),(1,2,2,1))
n=40; ww=[np.random.randn(n,N)/np.sqrt(N) for N in shape]
ya=np.einsum('ijk,wi,wj,wk->w',Ad,*ww)
out={}
for it in (1,2,4):
  for lab,G,x in (('ragged',man.MANIFOLD,x0),('uniform',ut3m.UNIFORM_MANIFOLD,ut3.UniformTuckerTensorTrain.from_t3(x0)),('rcw',man.COREWISE,x0)):
    x,_=opt.adam(G,'apply',ww,ya,x,np.random.default_rng(0),16,max_iter=it)
    X=(x.to_t3() if hasattr(x,'to_t3') else x).to_dense(); out['%s%d'%(lab,it)]=X
np.savez(sys.argv[1],**out)
