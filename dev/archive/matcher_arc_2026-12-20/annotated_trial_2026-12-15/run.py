import numpy as np, re, typing as typ, newform as nf, engine
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as u, t3toolbox.manifold as m, t3toolbox.uniform_tangent_vectors as ut
from t3toolbox.backend.algebra import tv_operations as tv, fv_conversions as fc
from t3toolbox.backend.base.type_patterns import match_types
src=open('newform.py').read(); blocks=re.findall(r'#\[(\w+ [AB])\]\n(.*?)(?=#\[\w+(?: [AB])?\]\n|\Z)', src.replace('    #[]\n',''), re.S)
ns=dict(vars(nf)); F={}
for name,code in blocks: exec(code,ns); F[name]=ns[name.split()[0]]
np.random.seed(0)
x=t3.TuckerTensorTrain.randn((5,6,7),(2,3,4),(1,2,3,1),stack_shape=(3,)); ux=u.UniformTuckerTensorTrain.from_t3(x)
fr=m.MANIFOLD.base_point(x).frame; v=m.MANIFOLD.randn(fr,tangent_stack_shape=(2,)); f,c=v.data
def show(l,g):
    try: s=g(); print('%-34s ok  form=%s  %s'%(l,s.tags.get('form'),{k:s.sizes[k] for k in list(s.sizes)[:6]}))
    except Exception as e: print('%-34s %s: %s'%(l,type(e).__name__,str(e).split('\n')[0][:200]))
for k in 'AB': show('t3_zeros '+k,lambda: F['t3_zeros '+k]([5,6,7],[2,3,4],(1,2,3,1),(3,)))
show('left_svd',lambda: F['left_svd B'](np.zeros((9,2,3,4))))
for k in 'AB':
    show('tv_to_dense '+k,lambda: F['tv_to_dense '+k](f,c,None)); show('  its return, open on the left',lambda: match_types('r',given={'left_open':True,'right_open':False,'K':(2,),'C':(3,)},ret=(tv.tv_to_dense(f,c,left_boundary=None),engine.patterns(F['tv_to_dense '+k])['return'])))
    show('  three stores',lambda: F['tv_to_dense '+k](f[:3],c))
show('fv_to_t3 ragged',lambda: F['fv_to_t3 B']((True,0),f,c))
uf=tuple(np.zeros(s) for s in ((3,3,4,7),(3,3,3,4,3),(3,3,3,4,3),(3,3,3,4,3))); uc=(np.zeros((3,2,3,4,7)),np.zeros((3,2,3,3,4,3)))
show('fv_to_t3 uniform',lambda: F['fv_to_t3 B']((True,0),uf,uc)); show('fv_to_t3 mixed',lambda: F['fv_to_t3 B']((True,0),f,uc))
show('ut3_scale',lambda: F['ut3_scale B'](ux.data,np.ones(3))); show('  a wrong s',lambda: F['ut3_scale B'](ux.data,np.ones(4)))
r=[np.zeros((2,4,3,n)) for n in (5,6,7)]
show('probe_data_metric',lambda: F['probe_data_metric B']((1,),r,None,[np.zeros((2,1,3,n)) for n in (5,6,7)],None))
same=[str(engine.patterns(F[n+' A']))==str(engine.patterns(F[n+' B'])) for n in ('t3_zeros','tv_to_dense')]; print('layouts A and B state the same patterns:',same)
