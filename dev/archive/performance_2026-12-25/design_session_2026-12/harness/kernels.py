"""The engine calls of the operations, and the drivers that run them over the sample layout (SPEC.md).

A kernel is one engine call on one ordinary batch:    kernel(point, chunk) -> (sums, kept)
    point   (frame arrays, centers, coordinates, core directions)
    chunk   dict(sample=, y=, held=): the arrays that have the samples W; held is a dict name -> variable
    sums    a tuple of the outputs with no W, which add up over the chunks
    kept    a dict name -> variable of the outputs that keep W
A driver turns it into a function of the same form on a chunk whose arrays have the leading axes (A,) or (S, A).
"""
from typing import Any, Callable, Dict

import numpy as np

WANT = dict(build=('f',), value=('f',), fg=('f', 'g'), grad=('g',), gn=('JtJp',), gn_nohold=('JtJp',),
            exact=('JtJp', 'Kp'))
AXIS = 'shards'


def _tmap(fn, *trees):
    import jax
    return jax.tree_util.tree_map(fn, *trees)


def _like(tree, template):
    """The same leaves in the nest of the template (a ragged output may come as lists or as tuples)."""
    import jax
    return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(template), jax.tree_util.tree_leaves(tree))


def _batch(c, chunk):
    from t3toolbox.backend.optimization import fitting
    if c['kind'] == 'entries':
        return fitting.EntriesBatch(chunk['sample'], chunk['y'])
    cls = fitting.ProbeBatch if c['kind'] == 'probe' else fitting.ApplyBatch
    return cls(tuple(c['order']), chunk['sample'], chunk['y'])


def _sums_like(c, point):
    """Arrays with the shapes of the sums: f a number, g and JtJp like the centers, Kp like the core directions."""
    frame, centers, _, core_directions = point
    core = centers[0][0] if isinstance(centers[0], tuple) else centers[0]
    like = dict(f=core[(0,) * core.ndim], g=centers, JtJp=centers, Kp=core_directions)
    return tuple(like[name] for name in WANT[c['op']])


def one_call(c: Dict[str, Any], static) -> Callable:
    """The kernel of c['op']: one call of ``fit_variables``, as ``LocalModel`` makes it."""
    from t3toolbox.backend.optimization import fitting
    from t3toolbox.backend.sampling import sampling_variables as sv
    want = WANT[c['op']]

    def kernel(point, chunk):
        frame, centers, coordinates, core_directions = point
        held = sv.HeldVariables(**chunk['held']) if chunk['held'] else None
        values, held_out = fitting.fit_variables(tuple(frame) + tuple(static), _batch(c, chunk), want, centers=centers,
                                                 coordinates=coordinates, core_directions=core_directions, held=held)
        kept = {name: held_out[name] for name in held_out.keys()} if c['op'] == 'build' else {}
        return _like(values, _sums_like(c, point)), kept
    return kernel


# ---------------------------------------------------------------------------------------------------------------------
# Two levels inside one chunk (driver 'scan2')
# ---------------------------------------------------------------------------------------------------------------------
_SEED_LEAVES_CHAINS = ('w_tilde', 'xi_tilde', 'mu_tilde', 'nu_tilde')


def two_stages(c: Dict[str, Any], static) -> Callable:
    """The kernel of 'grad' or 'gn' in two stages: the seed, leaves and chains for all B samples at once, then the
    blocks from them, over sub-chunks of B / A2 samples.

    For 'gn' the chains of the adjoint seeded by ``M J p`` are private nodes of the engine, which can be neither wanted
    nor held. But ``JtJp`` is ``g`` with the seed ``JtJp_seed`` in the place of ``w_tilde`` (one direction, no stack
    K), and ``w_tilde`` can be held: so the seed is computed first, and everything after it is the gradient's."""
    from t3toolbox.backend.sampling import sampling_variables as sv
    import jax
    kind, order, m = c['kind'], tuple(c['order']), len(c['order'])
    lead = 1 if c['layout'] == 'uniform' else 0
    b = c['chunk'] // c['inner']

    def part(name, value, i):                                               # the samples of sub-chunk i
        axis = m if name == 'w_tilde' and kind != 'probe' else lead + m     # where W is; apply's w_tilde has no mode axis
        if c['backend'] == 'jax':
            return _tmap(lambda a: jax.lax.dynamic_slice_in_dim(a, i * b, b, axis), value)
        return _tmap(lambda a: a[(slice(None),) * axis + (slice(i * b, (i + 1) * b),)], value)

    def kernel(point, chunk):
        arrays, centers, coordinates, _ = point
        frame = tuple(arrays) + tuple(static)
        held = dict(chunk['held'])

        def ask(sample, want, held, **more):
            return sv.sampling_variables(kind, frame, sample, want, order=order, centers=centers,
                                         held=sv.HeldVariables(**held), **more)
        # stage 1, all B samples
        if c['op'] == 'gn':
            (held['w_tilde'],) = ask(chunk['sample'], ('JtJp_seed',), held, coordinates=coordinates)
        free = sv.computed_names(kind, frame, chunk['sample'], ('g',), order=order, centers=centers,
                                 held=sv.HeldVariables(**held))
        stage1 = tuple(name for name in _SEED_LEAVES_CHAINS if name in free)
        held.update(zip(stage1, ask(chunk['sample'], stage1, held)))
        held.pop('r')                                                       # only the seed reads it
        template = _sums_like(c, point)

        # stage 2, sub-chunks
        def body(total, i):
            sub = {name: part(name, value, i) for name, value in held.items()}
            blocks = ask(part('sample', chunk['sample'], i), ('g',), sub)
            return _add(total, _like(blocks, template)), None
        return _loop(c, body, template, np.arange(c['inner']))[0], {}
    return kernel


# ---------------------------------------------------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------------------------------------------------
def _add(total, part):
    return part if total is None else _tmap(lambda a, b: a + b, total, part)


def _loop(c, body, template, xs):
    """``lax.scan(body, zeros, xs)`` under jit; a Python loop on the eager backends."""
    import jax
    import jax.numpy as jnp
    if c['backend'] == 'jax':
        zeros = _tmap(lambda a: jnp.zeros(a.shape, a.dtype), template)
        return jax.lax.scan(body, zeros, xs)
    total, outs = None, []
    for k in range(len(jax.tree_util.tree_leaves(xs)[0])):
        total, out = body(total, _tmap(lambda a: a[k], xs))
        outs.append(out)
    stack = np.stack if c['backend'] == 'numpy' else jnp.stack
    return total, _tmap(lambda *parts: stack(parts), *outs)


def make_driver(c: Dict[str, Any], static, mesh=None) -> Callable:
    """The function that is timed: fn(point, chunk) -> (sums, kept), over the case's sample layout."""
    kernel = (two_stages if c['driver'] == 'scan2' else one_call)(c, static)
    if c['driver'] == 'whole':
        return kernel

    def over_chunks(point, chunks):                         # chunks: leading axis A
        if c['n_chunks'] == 1:                              # no scan
            sums, kept = kernel(point, _tmap(lambda a: a[0], chunks))
            return sums, _tmap(lambda a: a[None], kept)

        def body(total, chunk):
            sums, kept = kernel(point, chunk)
            return _add(total, sums), kept
        return _loop(c, body, _sums_like(c, point), chunks)

    if c['driver'] in ('scan', 'scan2'):
        return over_chunks

    import jax
    from jax.sharding import PartitionSpec as P

    def one_device(point, chunks):                          # chunks: leading axes (1, A), this device's shard
        sums, kept = over_chunks(point, _tmap(lambda a: a[0], chunks))
        return jax.lax.psum(sums, AXIS), _tmap(lambda a: a[None], kept)
    # check_vma=False: with the check on, jax types a value by whether it varies over the devices, and refuses the
    # engine's sweeps: their start is a constant and their carry varies. The check is a type check (and matters for
    # derivatives, of which there are none here); the sums are made equal on all devices by the psum above.
    return jax.shard_map(one_device, mesh=mesh, in_specs=(P(), P(AXIS)), out_specs=(P(), P(AXIS)), check_vma=False)


def make_mesh(c: Dict[str, Any]):
    if c['driver'] != 'shard':
        return None
    import jax
    devices = jax.devices()
    if len(devices) < c['n_shards']:
        raise ValueError('n_shards = %d, and jax sees %d devices' % (c['n_shards'], len(devices)))
    return jax.sharding.Mesh(np.array(devices[:c['n_shards']]), (AXIS,))


def place(c: Dict[str, Any], problem, mesh=None):
    """(point, chunk) of the problem on the case's device(s); no held variables yet."""
    point = (problem.frame, problem.centers, problem.coordinates, problem.core_directions)
    chunk = dict(sample=problem.sample, y=problem.y)
    if c['driver'] == 'shard':
        import jax
        from jax.sharding import NamedSharding, PartitionSpec as P
        return (jax.device_put(point, NamedSharding(mesh, P())),
                dict(jax.device_put(chunk, NamedSharding(mesh, P(AXIS))), held={}))
    chunk = _tmap(lambda a: a[0, 0] if c['driver'] == 'whole' else a[0], chunk)
    if c['backend'] != 'numpy':
        import jax.numpy as jnp
        point, chunk = _tmap(jnp.asarray, (point, chunk))
    return point, dict(chunk, held={})
