"""How much memory do compiled programs hold, and is it released? Compile many distinct programs; watch RSS."""
import sys, os, gc, ctypes, time, numpy as np, jax, jax.numpy as jnp
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.frame_variations_format as bvf, t3toolbox.manifold as t3m
from t3toolbox.backend.sampling import probing
mode = sys.argv[1]                     # 'jit' or 'trace'
cache = sys.argv[2] if len(sys.argv) > 2 else None
if cache:
    jax.config.update('jax_compilation_cache_dir', cache)
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)
    jax.config.update('jax_persistent_cache_min_entry_size_bytes', -1)
def rss():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS'): return int(line.split()[1]) / 1024
def maps():
    with open('/proc/self/maps') as f: return sum(1 for _ in f)
np.random.seed(0)
def fixtures(k):                       # a different shape for each k, so every program is distinct
    S = ((6 + k, 7, 8), (3, 4, 3), (1, 3, 2, 1))
    x = t3.TuckerTensorTrain.randn(*S).to_jax()
    ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*S)).to_jax()
    ww = tuple(jnp.array(np.random.randn(2, N)) for N in S[0])
    frame, var = bvf.t3_orthogonal_representations(x)
    return [
     (lambda a: a.t3svd(max_tucker_ranks=(2, 2, 2))[0], (x,)),
     (lambda d, w: probing.t3_probe(d, w), (x.data, ww)),
     (lambda a: bvf.t3_orthogonal_representations(a), (x,)),
     (lambda u: u.t3svd(max_tucker_ranks=2)[0], (ux,)),
     (lambda u: (u + u).norm(), (ux,)),
     (lambda f, v: t3m.MANIFOLD.retract(t3m.T3Tangent(f, v)), (frame, var)),
    ]
fixtures(0)                            # warm imports and eager paths
base = rss(); n = 0; t0 = time.time()
print('%s: start RSS %.0f MB, %d mappings' % (mode, base, maps()))
for k in range(1, 9):
    for fn, args in fixtures(k):
        if mode == 'jit':
            jax.block_until_ready(jax.tree_util.tree_leaves(jax.jit(fn)(*args)))
        else:
            jax.make_jaxpr(fn)(*args)
        n += 1
    print('  after %2d programs: RSS %.0f MB (+%.1f MB each), %d mappings, %.0f s' % (n, rss(), (rss() - base) / n, maps(), time.time() - t0))
peak = rss()
gc.collect(); print('  after gc.collect():        RSS %.0f MB' % rss())
jax.clear_caches(); gc.collect(); print('  after jax.clear_caches():  RSS %.0f MB, %d mappings' % (rss(), maps()))
ctypes.CDLL('libc.so.6').malloc_trim(0); print('  after malloc_trim:         RSS %.0f MB' % rss())
print('  held per program %.1f MB; released by clear_caches %.0f%%' % ((peak - base) / n, 100 * (peak - rss()) / max(peak - base, 1e-9)))
