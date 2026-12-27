"""What jax does with masks that are traced leaves of a bundled object, against masks passed beside the data.

A toy "uniform chain": cores (d, r, n, r) with an edge mask (d+1, r). No library code is used.
Run: <env python> e1_jax_bundled_vs_unbundled.py
"""
import dataclasses
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)
print('jax', jax.__version__)


def report(name, f):
    try:
        out = f()
        print('  OK   %-58s %s' % (name, out if out is not None else ''))
    except Exception as e:  # noqa
        msg = str(e).strip().splitlines()[0][:150]
        print('  FAIL %-58s %s: %s' % (name, type(e).__name__, msg))


# ---------------------------------------------------------------- the toy
d, r, n = 4, 6, 3
rng = np.random.default_rng(0)
cores = jnp.asarray(rng.standard_normal((d, r, n, r)))


def prefix(ranks, pad):
    return jnp.arange(pad) < jnp.asarray(ranks)[:, None]


def value(cores, mask):                       # sum of all entries of the masked chain, closed with ones
    m = mask.astype(cores.dtype)
    masked = cores * m[:-1, :, None, None] * m[1:, None, None, :]
    v = m[0]
    for i in range(d):
        v = jnp.einsum('a,aib->b', v, masked[i])
    return jnp.sum(v * m[-1])


mask5 = prefix([1, 5, 5, 5, 1], r)
mask3 = prefix([1, 3, 2, 3, 1], r)

# ---------------------------------------------------------------- 1. bundled, masks as traced children
@dataclasses.dataclass(frozen=True)
class Bundled:
    cores: object
    mask: object


jax.tree_util.register_pytree_node(Bundled, lambda x: ((x.cores, x.mask), None), lambda aux, ch: Bundled(*ch))
f_b = lambda x: value(x.cores, x.mask)
xb5, xb3 = Bundled(cores, mask5), Bundled(cores, mask3)

print('\n1. BUNDLED: the mask is a traced child of the object')
traces = []
def f_b_counted(x):
    traces.append(1)
    return f_b(x)
jf = jax.jit(f_b_counted)
report('jit, two rank patterns', lambda: (float(jf(xb5)), float(jf(xb3)), 'traces=%d' % len(traces)))
report('grad', lambda: jax.grad(f_b)(xb5))
def g_allow_int():
    g = jax.grad(f_b, allow_int=True)(xb5)
    return 'grad.cores %s %s | grad.mask dtype=%s' % (g.cores.shape, g.cores.dtype, g.mask.dtype)
report('grad(allow_int=True)', g_allow_int)
def use_float0():
    g = jax.grad(f_b, allow_int=True)(xb5)
    return f_b(Bundled(xb5.cores - 0.1 * g.cores, g.mask))        # a user who reuses the "gradient object"
report('  ... then using the gradient object as an object', use_float0)
def tree_step():
    g = jax.grad(f_b, allow_int=True)(xb5)
    return jax.tree_util.tree_map(lambda p, q: p - 0.1 * q, xb5, g)   # what optax / a hand-written step does
report('  ... then tree_map(p - lr * g) over the whole object', tree_step)
report('jvp with a bundled tangent (mask tangent = zeros bool)',
       lambda: jax.jvp(f_b, (xb5,), (Bundled(cores, jnp.zeros_like(mask5)),))[1])
def jvp_float0():
    t = Bundled(cores, np.zeros(mask5.shape, dtype=jax.dtypes.float0))
    return float(jax.jvp(f_b, (xb5,), (t,))[1])
report('jvp with a float0 mask tangent', jvp_float0)
report('vmap over a stack of bundled objects',
       lambda: jax.vmap(f_b)(Bundled(jnp.stack([cores, cores]), jnp.stack([mask5, mask3]))))
def scan_carry():
    def body(x, _):
        return Bundled(x.cores * 0.5, x.mask), f_b(x)
    return jax.lax.scan(body, xb5, jnp.arange(3))[1]
report('lax.scan carrying the bundled object', scan_carry)
def optax_step():
    import optax
    opt = optax.sgd(0.1)
    state = opt.init(xb5)
    g = jax.grad(f_b, allow_int=True)(xb5)
    upd, state = opt.update(g, state)
    return type(optax.apply_updates(xb5, upd)).__name__
report('optax.sgd on the bundled object', optax_step)

# ---------------------------------------------------------------- 2. bundled, masks as float
print('\n2. BUNDLED, float masks')
xf5 = Bundled(cores, mask5.astype(cores.dtype))
def g_float():
    g = jax.grad(f_b)(xf5)
    return 'grad.mask is nonzero: %s (norm %.3g)' % (bool(jnp.any(g.mask != 0)), float(jnp.linalg.norm(g.mask)))
report('grad', g_float)
def step_float():
    g = jax.grad(f_b)(xf5)
    new = jax.tree_util.tree_map(lambda p, q: p - 0.1 * q, xf5, g)
    return 'mask after one step is still 0/1: %s' % bool(jnp.all((new.mask == 0) | (new.mask == 1)))
report('one gradient step over the object', step_float)

# ---------------------------------------------------------------- 3. masks static in aux (today)
print('\n3. TODAY: masks static in aux_data, hashed by value')
class HashedMask:
    def __init__(self, m):
        self.m = np.asarray(m)
    def __hash__(self):
        return hash(self.m.tobytes())
    def __eq__(self, o):
        return self.m.tobytes() == o.m.tobytes()

@dataclasses.dataclass(frozen=True)
class Static:
    cores: object
    mask: HashedMask

jax.tree_util.register_pytree_node(Static, lambda x: ((x.cores,), x.mask), lambda aux, ch: Static(ch[0], aux))
f_s = lambda x: value(x.cores, jnp.asarray(x.mask.m))
traces3 = []
def f_s_counted(x):
    traces3.append(1)
    return f_s(x)
js = jax.jit(f_s_counted)
xs5, xs3 = Static(cores, HashedMask(mask5)), Static(cores, HashedMask(mask3))
report('jit, two rank patterns', lambda: (float(js(xs5)), float(js(xs3)), 'traces=%d' % len(traces3)))
report('grad', lambda: jax.grad(f_s)(xs5).cores.shape)
report('vmap over a stack (mask has a stack axis)',
       lambda: jax.vmap(f_s)(Static(jnp.stack([cores, cores]), HashedMask(np.stack([mask5, mask3])))))

# ---------------------------------------------------------------- 4. unbundled
print('\n4. UNBUNDLED: f(cores, mask)')
traces4 = []
def value_counted(c, m):
    traces4.append(1)
    return value(c, m)
ju = jax.jit(value_counted)
report('jit, two rank patterns', lambda: (float(ju(cores, mask5)), float(ju(cores, mask3)), 'traces=%d' % len(traces4)))
report('jit, mask given as numpy (host)', lambda: (float(ju(cores, np.asarray(mask5))), 'traces=%d' % len(traces4)))
report('grad wrt the data', lambda: jax.grad(value)(cores, mask5).shape)
report('value_and_grad', lambda: jax.value_and_grad(value)(cores, mask5)[1].shape)
report('jvp wrt the data, mask closed over', lambda: float(jax.jvp(lambda c: value(c, mask5), (cores,), (cores,))[1]))
report('hessian-vector product', lambda: jax.jvp(jax.grad(value), (cores, mask5),
                                                 (cores, np.zeros(mask5.shape, jax.dtypes.float0)))[1].shape)
report('vmap over data and masks', lambda: jax.vmap(value)(jnp.stack([cores, cores]), jnp.stack([mask5, mask3])))
report('vmap over data, one mask', lambda: jax.vmap(value, in_axes=(0, None))(jnp.stack([cores, cores]), mask5))
def scan_grow():
    def body(carry, _):
        c, ranks = carry
        m = prefix(ranks, r)
        return (c, jnp.minimum(ranks + jnp.array([0, 1, 1, 1, 0]), r)), value(c, m)
    return jax.lax.scan(body, (cores, jnp.array([1, 1, 1, 1, 1])), jnp.arange(4))[1]
report('lax.scan in which the ranks GROW inside the compiled loop', scan_grow)
def optax_u():
    import optax
    opt = optax.adam(0.1)
    state = opt.init(cores)
    g = jax.grad(value)(cores, mask5)
    upd, state = opt.update(g, state)
    return optax.apply_updates(cores, upd).shape
report('optax.adam on the data', optax_u)

# a mask holder that is a pytree of bool leaves, as a second argument
@dataclasses.dataclass(frozen=True)
class Masks:
    edge: object
jax.tree_util.register_pytree_node(Masks, lambda x: ((x.edge,), None), lambda aux, ch: Masks(*ch))
f_h = lambda c, m: value(c, m.edge)
traces5 = []
def f_h_counted(c, m):
    traces5.append(1)
    return f_h(c, m)
jh = jax.jit(f_h_counted)
report('jit with a mask-holder argument, two patterns',
       lambda: (float(jh(cores, Masks(mask5))), float(jh(cores, Masks(mask3))), 'traces=%d' % len(traces5)))
report('grad wrt data with a mask-holder second argument', lambda: jax.grad(f_h)(cores, Masks(mask5)).shape)
report('grad wrt BOTH by mistake: argnums=(0, 1)', lambda: jax.grad(f_h, argnums=(0, 1))(cores, Masks(mask5)))
report('host read of a concrete jax mask: int(mask.sum())', lambda: int(mask5.sum()))
def host_read_traced():
    return jax.jit(lambda m: int(m.sum()))(mask5)
report('host read of a traced mask: int(mask.sum())', host_read_traced)
