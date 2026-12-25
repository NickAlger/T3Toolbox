import numpy as np, t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as t3m, t3toolbox.fitting as fitting, t3toolbox.optimizers as opt
for d in (5,6,7):
    for c in (1.,100.):
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn((5,)*d,(2,)*d,(1,)+(2,)*(d-1)+(1,))
        x = t3.TuckerTensorTrain(tuple(B*c for B in x.data[0]), x.data[1])
        ww=[np.random.randn(700,5) for _ in range(d)]
        b=fitting.ApplyBatch((),ww,x.apply(ww))
        try: fitting.local_model(t3m.MANIFOLD,b,x); m='ok'
        except Exception as e: m=type(e).__name__+' '+str(e)[:250]
        print(d,c,m)
