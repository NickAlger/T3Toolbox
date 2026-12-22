"""K7 design: what layer 2 (the door) adds to one engine call: the plugin's adaptation (a copy of each input with
junk in its padding) against the call itself, on a uniform manifold frame, probe kind, f and g wanted. Medians of
repeated timings, numpy, one thread of this shared machine."""
import sys, time, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'proto'))
import _hostile_padding as hp
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.packing as packing
import t3toolbox.backend.ufv_conversions as ufc

for shape, ranks, W in (((10, 12, 9, 11), (4, 5, 4, 3), 50), ((20, 20, 20, 20, 20), (6, 6, 6, 6, 6), 200)):
    np.random.seed(0)
    d = len(shape)
    x = t3.TuckerTensorTrain.randn(shape, ranks, (1,) + (5,) * (d - 1) + (1,))
    fr = t3m.MANIFOLD.frame(x)
    tan = t3m.MANIFOLD.randn(fr)
    uf = ufc.t3frame_to_ut3frame(fr.data)
    uv = ufc.t3variations_to_ut3variations(tan.variations.data)
    ww = packing.pack_vectors([np.random.randn(W, n) for n in shape])
    y = packing.pack_vectors([np.random.randn(W, n) for n in shape])
    args = dict(kind='probe', frame=uf, sample=ww, want=('f', 'g', 'JtJp'), y=y, variations=uv[:2])
    def call(a):
        return sv.sampling_variables(a['kind'], a['frame'], a['sample'], a['want'], y=a['y'], variations=a['variations'])
    def timeit(f, n=15):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts))
    t_call = timeit(lambda: call(args))
    t_door = timeit(lambda: hp._engine_door(dict(args)))
    print('shape %s ranks %s W %d: engine call %.4f s, door adaptation %.4f s (%.1f%%)'
          % (shape, ranks, W, t_call, t_door, 100 * t_door / t_call))
