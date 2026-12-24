"""The case schema and the synthetic problem of a case (SPEC.md, "A case" and "The problem").

Everything here is made on the host, in numpy and float64, and cast to the case's dtype at the end, so that making the
problem compiles nothing and a float32 case is the rounded float64 one.
"""
import dataclasses as dc
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

import rules

OPS = ('build', 'value', 'fg', 'grad', 'gn', 'gn_nohold', 'exact')
NEEDS_HELD = ('grad', 'gn', 'exact')
NEEDS_DIRECTION = ('gn', 'gn_nohold', 'exact')

DEFAULTS = dict(
    kind='probe', layout='uniform', d=4, N=20, n=4, r=4, n_pad=None, r_pad=None, order=[], leaf_slots=None,
    dtype='float64', seed=0,                                                              # the problem
    chunk=64, n_chunks=1, n_shards=1,                                                     # B, A, S
    op='fg', driver='whole', inner=1,                                                     # the operation
    first_pair='default', carrier='default', form='default', sites='scan', backend='jax', matmul_precision=None,
    min_time=1.0, min_reps=5, compare_float64=False, count_equations=False,               # measuring options
    tag=None,                                                                             # the experiment's name
)
PROBLEM_FIELDS = ('kind', 'layout', 'd', 'N', 'n', 'r', 'n_pad', 'r_pad', 'order', 'leaf_slots', 'dtype', 'seed')

CHOICES = dict(
    kind=('probe', 'apply', 'entries'), layout=('uniform', 'ragged'), dtype=('float64', 'float32'), op=OPS,
    driver=('whole', 'scan', 'scan2', 'shard'), backend=('jax', 'numpy', 'jax_eager'),
    first_pair=('default',) + tuple(rules.FIRST_PAIR_RULES), carrier=('default',) + tuple(rules.CARRIER_RULES),
    form=('default', 'loop', 'scan'), sites=('scan', 'vmap'),
)


def filled(given: Dict[str, Any], defaults: Dict[str, Any], choices: Dict[str, Tuple]) -> Dict[str, Any]:
    """The case with every field; an unknown field or value raises."""
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise ValueError('unknown fields %s; the fields are %s' % (unknown, sorted(defaults)))
    case = dict(defaults, **given)
    for name, allowed in choices.items():
        if case[name] not in allowed:
            raise ValueError('%s = %r; the choices are %s' % (name, case[name], list(allowed)))
    return case


def full_case(given: Dict[str, Any]) -> Dict[str, Any]:
    """The case with its defaults, checked."""
    c = filled(given, DEFAULTS, CHOICES)
    c['order'] = list(c['order'])
    if c['leaf_slots'] is None:
        c['leaf_slots'] = [2] * len(c['order'])
    if c['layout'] == 'uniform':
        c['n_pad'], c['r_pad'] = c['n_pad'] or c['n'], c['r_pad'] or c['r']

    def need(ok, why):
        if not ok:
            raise ValueError('case: ' + why)
    need(len(c['leaf_slots']) == len(c['order']), 'leaf_slots needs one entry per jet axis')
    need(c['kind'] != 'entries' or not c['order'], 'the entries kind has no jets (order [])')
    need(c['layout'] == 'uniform' or c['n_pad'] is None and c['r_pad'] is None, 'n_pad and r_pad are for the uniform layout')
    need(c['driver'] != 'whole' or c['n_chunks'] == c['n_shards'] == 1, "driver 'whole' needs n_chunks = n_shards = 1")
    need(c['driver'] == 'shard' or c['n_shards'] == 1, "n_shards > 1 needs driver 'shard'")
    need(c['driver'] != 'shard' or c['backend'] == 'jax', "driver 'shard' needs backend 'jax'")
    need(c['driver'] == 'scan2' or c['inner'] == 1, "inner is for driver 'scan2'")
    need(c['driver'] != 'scan2' or c['op'] in ('grad', 'gn'), "driver 'scan2' is for op 'grad' and 'gn'")
    need(c['chunk'] % c['inner'] == 0, 'inner must divide chunk')
    return c


@dc.dataclass
class Problem:
    """What a fit hands the engine. Per-mode objects are tuples of d arrays (ragged) or one array (uniform)."""
    frame:            Tuple                 # D, U, L, R: the arrays of the frame
    static:           Tuple                 # (shape, masks) of a uniform frame, host data; () on ragged
    centers:          Tuple                 # Vc, Hc
    coordinates:      Optional[Tuple]       # a gauged direction p (V, H), |p| = |X|; None if the op takes none
    core_directions:  Optional[Tuple]       # its lift to core directions; for op 'exact'
    sample:           Any                   # every array with the leading axes (S, A), then one ordinary batch of B
    y:                Any                   #   likewise
    facts:            Dict[str, Any]        # the ranks and sizes actually used, for the record


def _tree(fn, x):
    """fn on every array of a nest of tuples and lists, which become tuples."""
    return tuple(_tree(fn, a) for a in x) if isinstance(x, (tuple, list)) else fn(x)


def _point(c):
    """The random point: its geometry, its frame and centers, and its ranks."""
    import t3toolbox.backend.algebra.ranks as ranks
    import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
    from t3toolbox.backend.optimization import geometry
    d, N = c['d'], c['N']
    shape = (N,) * d
    # The geometry works at minimal ranks: the ranks asked for are cut where the network cannot fill them (r near the
    # ends, n where r[i] r[i+1] is smaller), as a fit does. The padded widths stay the ones asked for.
    n, r = ranks.compute_minimal_ranks(shape, (c['n'],) * d, (1,) + (c['r'],) * (d - 1) + (1,))
    n, r = tuple(map(int, n)), tuple(map(int, r))
    rng = np.random.default_rng([c['seed'], 0])
    B = [rng.standard_normal((n[i], N)) for i in range(d)]
    G = [rng.standard_normal((r[i], n[i], r[i + 1])) for i in range(d)]
    # |X| = sqrt(number of entries): then the entries, and the values at unit-norm vectors, are of size about 1, like y
    ragged = geometry.ManifoldGeometryOps()
    G[-1] = G[-1] * (math.sqrt(math.prod(shape)) / math.sqrt(float(ragged.point_norm_sq((tuple(B), tuple(G))))))
    x = (tuple(B), tuple(G))
    if c['layout'] == 'ragged':
        geom = ragged
    else:
        data = ut3_conversions.t3_to_ut3(x, N=N, n=c['n_pad'], r=c['r_pad'])
        geom, x = geometry.UniformManifoldGeometryOps.from_point(data), tuple(data[:2])
    frame, centers = geom.base_point(x)
    return geom, frame, centers, shape, n, r


def _direction(c, geom, frame, centers, size):
    """A random gauged direction with |p| = size, and its core directions (the optimizer's lift) for 'exact'."""
    rng = np.random.default_rng([c['seed'], 3])
    p = geom.riesz(frame, _tree(lambda a: rng.standard_normal(np.shape(a)), centers), aux=None)
    scale = size / math.sqrt(float(geom.inner(frame, p, p)))
    p = _tree(lambda a: a * scale, p)
    if c['op'] != 'exact':
        return p, None
    curvature = geom.curvature_precompute(frame, centers, p, None, None)     # the lift reads its lift factors only,
    return p, geom.lift(frame, p, curvature)                                 #   not the gradient, for which p stands in


def _chunk(c, sample_rng, y_rng):
    """The next B samples as a library batch. The samples are drawn one after another from one stream, which gives
    the numbers of one flat draw of all M = S A B samples: a problem is the same however it is cut into chunks."""
    from t3toolbox.backend.optimization import fitting, uniform_fitting
    d, N, B, order, m = c['d'], c['N'], c['chunk'], tuple(c['order']), len(c['order'])
    F, F_in = tuple(k + 1 for k in order), tuple(c['leaf_slots'])
    if c['kind'] == 'entries':
        index = sample_rng.integers(0, N, size=(B, d))
        batch = fitting.EntriesBatch(tuple(index[:, i] for i in range(d)), y_rng.standard_normal(B))
    else:
        w = sample_rng.standard_normal((B, d) + F_in + (N,))
        w /= np.linalg.norm(w, axis=-1, keepdims=True)
        ww = [np.moveaxis(w[:, i], 0, m) for i in range(d)]                   # F_in + (B, N)
        if c['kind'] == 'apply':
            batch = fitting.ApplyBatch(order, ww, np.moveaxis(y_rng.standard_normal((B,) + F), 0, m))
        else:
            y = y_rng.standard_normal((B, d) + F + (N,))
            batch = fitting.ProbeBatch(order, ww, [np.moveaxis(y[:, i], 0, m) for i in range(d)])
    if c['layout'] == 'uniform':
        batch = uniform_fitting.pack_batch(batch, None if c['kind'] == 'entries' else N)
    return batch.sample, batch.y


def _copy_into(stacked, chunk, k):
    if isinstance(stacked, tuple):
        for a, b in zip(stacked, chunk):
            _copy_into(a, b, k)
    else:
        stacked[k] = chunk


def make_problem(c: Dict[str, Any]) -> Problem:
    """The problem of a full case, as numpy arrays of its dtype."""
    import t3toolbox.manifold as manifold
    dtype = np.dtype(c['dtype'])
    cast = lambda a: np.asarray(a, dtype) if np.asarray(a).dtype.kind == 'f' else np.asarray(a)
    geom, frame, centers, shape, n, r = _point(c)
    p, core_p = (_direction(c, geom, frame, centers, math.sqrt(math.prod(shape))) if c['op'] in NEEDS_DIRECTION
                 else (None, None))

    rngs = np.random.default_rng([c['seed'], 1]), np.random.default_rng([c['seed'], 2])
    S, A = c['n_shards'], c['n_chunks']
    stacked = None
    for k in range(S * A):                                  # into one array each, so the host never holds two copies
        chunk = _tree(cast, _chunk(c, *rngs))
        if stacked is None:
            stacked = _tree(lambda a: np.empty((S * A,) + a.shape, a.dtype), chunk)
        _copy_into(stacked, chunk, k)
    sample, y = _tree(lambda a: a.reshape((S, A) + a.shape[1:]), stacked)

    uniform = c['layout'] == 'uniform'
    D, U, L, R = frame[:4]
    padded = dict(N=D.shape[-1], nD=D.shape[-2], nU=U.shape[-2], rL=L.shape[-1], rR=R.shape[-1]) if uniform else None
    n_samples = S * A * c['chunk']
    per_sample = math.prod(k + 1 for k in c['order']) * (c['d'] * c['N'] if c['kind'] == 'probe' else 1)
    facts = dict(tucker_ranks=n, tt_ranks=r, padded_widths=padded, samples=n_samples, n_data=n_samples * per_sample,
                 n_unknowns=int(manifold.manifold_dim((shape, n, r))))
    return Problem(_tree(cast, frame[:4]), tuple(frame[4:]) if uniform else (), _tree(cast, centers),
                   None if p is None else _tree(cast, p), None if core_p is None else _tree(cast, core_p),
                   sample, y, facts)

