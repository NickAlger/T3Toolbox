"""Time of one query of a model under jax.jit on the engine copy (lib_engine), in one process each.
Usage: e11_timing_engine.py plan d N width W kind      (plan: off | on | pieces)
  off: close_ends_first=False, the library's behaviour; on: the closing vectors go into the end cores first, inside the
  engine; pieces: the prototype outside the engine (three_pieces.py).
Prints the seconds of the first call (with compiling) and the best of five later calls, for the build (f, g), the
Gauss-Newton product, the exact product's two engine queries, and the retraction and the frame for comparison."""
import sys, time
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import t3toolbox.backend.algebra.ut3_constructors as ut3c
import t3toolbox.backend.algebra.ut3_masking as ut3m
import t3toolbox.backend.algebra.ut3_operations as ut3o
import t3toolbox.backend.algebra.ufv_operations as ufvo
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.sampling.ut3_sampling as ut3s
import three_pieces as tp

tp.install()
which, kind = sys.argv[1], sys.argv[6]
d, N, width, W = (int(a) for a in sys.argv[2:6])
assert 'close_ends_first' in bfit.Plan.__dataclass_fields__, 'this is not the engine copy'
plan = {'pieces': tp.PiecesPlan(close_ends_first=False), 'on': bfit.Plan(), 'off': bfit.Plan(close_ends_first=False)}[which]
rng = np.random.default_rng(0)
np.random.seed(0)
shape, rank = (N,) * d, width - 2
nn, rr = (rank,) * d, (1,) + (rank,) * (d - 1) + (1,)
geom = bgeo.UT3ManifoldGeometryOps(shape)
ww = rng.standard_normal((d, W, N)) / np.sqrt(N)
(Bt, Gt), masks = ut3c.ut3_corewise_randn(shape, nn, rr)
target = ut3m.ut3_apply_masks((Bt, Gt), shape, masks)
y = ut3s.ut3_apply(target, ww) if kind == 'apply' else ut3s.ut3_probe(target, ww)
batch = (bfit.ApplyBatch if kind == 'apply' else bfit.ProbeBatch)((), ww, y)
cores, masks0 = ut3c.ut3_corewise_randn(shape, nn, rr)
x = (ut3o.ut3_widened(cores, n=width, r=width), ut3m.ut3_widened_masks(masks0, n=width, r=width))
to_jax = lambda tree: jax.tree_util.tree_map(jax.device_put, tree)
x, batch = to_jax(x), to_jax(batch)

frame, centers = geom.base_point(x)
p = tuple(jax.device_put(rng.standard_normal(c.shape)) for c in centers)
point = ufvo.ufv_point_cores(frame[:4], centers)
theta = tuple(jax.device_put(rng.standard_normal(c.shape)) for c in point)
keep = bfit._keeping_nothing(plan)


def at(stores, frame_masks):                             # the frame: its mode sizes are static, its masks are data
    return (*stores, shape, frame_masks)

def build(stores, frame_masks, centers, batch):
    return bfit.fit_variables(at(stores, frame_masks), batch, ('f', 'g'), plan, centers=centers, later=('JtJp', 'Kp'))

def gn(stores, frame_masks, centers, batch, held, p):
    return bfit.fit_variables(at(stores, frame_masks), batch, ('JtJp',), keep, centers=centers, coordinates=p, held=held)[0]

def exact(stores, frame_masks, centers, batch, held, p, theta):
    return bfit.fit_variables(at(stores, frame_masks), batch, ('JtJp', 'Kp'), keep, centers=centers, coordinates=p,
                              core_directions=theta, held=held)[0]

def retract(stores, frame_masks, centers, p):
    return geom.retract(at(stores, frame_masks), centers, p)


def timed(label, fn, *args):
    fn = jax.jit(fn)
    t = time.perf_counter(); out = jax.block_until_ready(fn(*args)); first = time.perf_counter() - t
    best = np.inf
    for _ in range(5):
        t = time.perf_counter(); jax.block_until_ready(fn(*args)); best = min(best, time.perf_counter() - t)
    print('RESULT %s %s d=%d N=%d width=%d W=%d %-10s first %.2f s   later %.2f ms' % (which, kind, d, N, width, W, label, first, 1e3 * best), flush=True)
    return out


stores, frame_masks = frame[:4], frame[5]
(_, held) = timed('build', build, stores, frame_masks, centers, batch)
timed('JtJp', gn, stores, frame_masks, centers, batch, held, p)
timed('JtJp+Kp', exact, stores, frame_masks, centers, batch, held, p, theta)
if which == 'off':
    timed('retract', retract, stores, frame_masks, centers, p)
    timed('frame', lambda x: geom.base_point(x), x)
