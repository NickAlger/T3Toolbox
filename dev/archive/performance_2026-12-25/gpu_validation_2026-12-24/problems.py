"""The test problems of the GPU validation, shared by the scripts beside it.

A target of norm 1 whose Tucker cores are scaled by 1/(i+1)^2 along the mode; unit-norm Gaussian sample vectors; float64.
The data is built in HOST memory (numpy) and moved to the device by the caller, so that the peak of device memory is the fit's.
"""
import concurrent.futures as cf
import json, socket
import numpy as np
import jax
import jax.numpy as jnp
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.fitting as fitting
import t3toolbox.backend.base.type_patterns as type_patterns

# At commit 0d5ff1e6e the check that a T3's boundary legs have size 1 misreads a ragged point with d = 6 (repro_d6.py): it raises
# falsely, and always under a trace. The check is skipped in these processes. It changes no computation.
type_patterns._wide_legs = lambda *_: None

SIZES = {'small': (6, 40, 6), 'medium': (6, 64, 8), 'large': (8, 128, 16)}    # d, N, true rank


def ranks(r, d, N):
    return (min(r, N),) * d, (1,) + (r,) * (d - 1) + (1,)


def make_target(size, seed=0):
    d, N, r = SIZES[size]
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn((N,) * d, *ranks(r, d, N))
    scale = (1.0 + np.arange(N)) ** -2.0
    x = t3.TuckerTensorTrain(tuple(B * scale for B in x.data[0]), x.data[1])
    return x * (1.0 / float(x.norm()))


def zero_start(size, r=None):
    d, N, true = SIZES[size]
    return t3.TuckerTensorTrain.zeros((N,) * d, *ranks(r or true, d, N))


def unit_vectors(W, d, N, seed):
    """d arrays (W, N) of unit-norm Gaussian rows; one thread per mode."""
    def one(i):
        a = np.random.default_rng((seed, i)).standard_normal((W, N))
        a /= np.sqrt(np.einsum('wi,wi->w', a, a))[:, None]
        return a
    with cf.ThreadPoolExecutor(d) as pool:
        return list(pool.map(one, range(d)))


def make_batch(size, kind, W, noise=1e-3, seed=0, piece=16384):
    """A ragged numpy batch: kind 'apply' (no jets) or 'jets' (probe, first-order jets). y is computed on the device by pieces."""
    d, N, _ = SIZES[size]
    target = make_target(size)
    tj = target.to_jax()
    ww = unit_vectors(W, d, N, 1000 + seed)
    if kind == 'jets':
        pp = unit_vectors(W, d, N, 2000 + seed)
        ww = [np.stack([w, p]) for w, p in zip(ww, pp)]                   # affine_jet(ww, pp): (2,) + W + (N,)
        del pp
        run = jax.jit(lambda x, vv: tuple(x.probe(vv, (1,))))
        y = [np.empty(w.shape) for w in ww]
        for s in range(0, W, piece):
            for a, b in zip(y, run(tj, [jnp.asarray(w[:, s:s + piece]) for w in ww])):
                a[:, s:s + piece] = np.asarray(b)
        rng = np.random.default_rng(3000 + seed)
        for a in y:                                                       # noise relative to each mode's rms, by slot
            for k in range(2):
                a[k] += noise * np.sqrt(np.mean(a[k] ** 2)) * rng.standard_normal(a[k].shape, dtype=np.float32)
        return fitting.ProbeBatch((1,), ww, y)
    run = jax.jit(lambda x, vv: x.apply(vv))
    y = np.concatenate([np.asarray(run(tj, [jnp.asarray(w[s:s + piece]) for w in ww])) for s in range(0, W, piece)])
    y = y + noise * np.sqrt(np.mean(y ** 2)) * np.random.default_rng(3000 + seed).standard_normal(W)
    return fitting.ApplyBatch((), ww, y)


def bytes_per_sample(size, kind):
    d, N, _ = SIZES[size]
    return 8 * (d * N * 4 if kind == 'jets' else d * N + 1)


def on_device(batch):
    return jax.tree_util.tree_map(jnp.asarray, batch)


def as_layout(x, layout):
    return ut3.UniformTuckerTensorTrain.from_t3(x) if layout == 'uniform' else x


def memory(device=0):
    return {k: int(v) for k, v in jax.local_devices()[device].memory_stats().items()}


def ready(tree):
    return jax.block_until_ready(tree)


def timed(fn, n=7):
    """Median, min and max seconds of n calls after one warm-up call (whose seconds are returned too)."""
    import time
    t = time.perf_counter(); ready(fn()); first = time.perf_counter() - t
    out = []
    for _ in range(n):
        t = time.perf_counter(); ready(fn()); out.append(time.perf_counter() - t)
    return dict(first=first, median=float(np.median(out)), min=min(out), max=max(out), n=n)


def rows_of(stats, names=('objective', 'cg_iters', 'rho', 'tr_accepted', 'wall_time')):
    get = lambda r, k: r.get(k) if isinstance(r, dict) else getattr(r, k, None)
    return [{k: (None if get(r, k) is None else float(get(r, k))) for k in names} for r in stats['history']]


def write(path, **line):
    line.update(host=socket.gethostname(), jax=jax.__version__, device=str(jax.devices()[0].device_kind))
    with open(path, 'a') as f:
        f.write(json.dumps(line) + '\n')
