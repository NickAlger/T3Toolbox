"""A prototype PackedVectors (plan 4.1), only to test what jax does with such a class. Not the design."""
import dataclasses as dc, numpy as np, jax, jax.numpy as jnp, warnings
warnings.simplefilter('ignore')
from t3toolbox.backend import common, packing
import t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3

@dc.dataclass(frozen=True, eq=False)
class PackedVectors(common.ExplicitEquality):
    array: object
    mode_sizes: tuple
    def __post_init__(self):
        object.__setattr__(self, 'mode_sizes', tuple(int(n) for n in self.mode_sizes))
        a = self.array
        if a.ndim < 2 or a.shape[0] != len(self.mode_sizes) or not all(0 <= n <= a.shape[-1] for n in self.mode_sizes):
            raise ValueError('bad PackedVectors')
    @classmethod
    def pack(cls, vectors, N=None, order=()):
        return cls(packing.pack_vectors(vectors, N, len_P=len(order)), tuple(np.shape(v)[-1] for v in vectors))

jax.tree_util.register_pytree_node(PackedVectors, lambda p: ((p.array,), p.mode_sizes),
                                   lambda aux, ch: PackedVectors(ch[0], aux))

np.random.seed(0)
x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)); ux = ut3.UniformTuckerTensorTrain.from_t3(x)
ww = [np.random.randn(3, N) for N in x.shape]
traces = [0]
def f(ux, p):
    traces[0] += 1
    assert p.mode_sizes == ux.shape and p.array.shape[-1] == ux.N
    return PackedVectors(ux.probe(p.array), ux.shape)
jf = jax.jit(f)
p1 = PackedVectors.pack(ww); p2 = PackedVectors.pack([w + 1 for w in ww])
jf(ux, p1); jf(ux, p2)
print('same sizes, new object, new values: traces =', traces[0], '(1 = no recompile)')
q = PackedVectors(p1.array, (4, 5, 5))          # same array shape, other mode sizes
try:
    jf(ux, q)
except AssertionError:
    pass
print('other mode sizes, same array shape: traces =', traces[0], '(2 = a new key, as it must)')
out = jf(ux, p1); print('jit returns a', type(out).__name__, out.mode_sizes)
# grad
g = jax.grad(lambda p: jnp.sum(ux.probe(p.array) ** 2))(PackedVectors(jnp.asarray(p1.array), p1.mode_sizes))
print('grad: a', type(g).__name__, 'padding of the gradient zero:', not np.any(np.asarray(g.array)[0, :, 4:]))
# tree_map to None
for what, fn in (('tree_map -> None', lambda: jax.tree_util.tree_map(lambda a: None, p1)),
                 ('vmap, the PackedVectors unmapped (in_axes None)', lambda: jax.vmap(lambda p, s: s * p.array.sum(), in_axes=(None, 0))(p1, jnp.arange(3.0))),
                 ('vmap over W (in_axes 1)', lambda: jax.vmap(lambda p: p.array.sum(), in_axes=1)(p1)),
                 ('vmap over the modes (in_axes 0)', lambda: jax.vmap(lambda p: p.array.sum())(p1)),
                 ('device_put', lambda: jax.device_put(p1)),
                 ('tree_unflatten with object()', lambda: jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(p1), [object()])),
                 ('== ', lambda: p1 == p2),
                 ('hash', lambda: hash(p1)),
                 ('np.asarray(pv)', lambda: np.asarray(p1).shape),
                 ('np.shape(pv)', lambda: np.shape(p1))):
    try:
        r = fn(); print('%-50s OK %s' % (what, type(r).__name__ if not isinstance(r, tuple) else r))
    except Exception as e:
        print('%-50s RAISE %s: %s' % (what, type(e).__name__, str(e)[:90]))
# precedent: a UniformTuckerTensorTrain unmapped in a vmap
try:
    jax.vmap(lambda u, s: s * u.tucker_supercore.sum(), in_axes=(None, 0))(ux, jnp.arange(3.0)); print('UT3 unmapped in vmap: OK')
except Exception as e:
    print('UT3 unmapped in vmap: RAISE', type(e).__name__, str(e)[:90])
