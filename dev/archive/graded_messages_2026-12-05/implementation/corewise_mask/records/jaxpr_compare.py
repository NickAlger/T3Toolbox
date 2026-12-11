import numpy as np, jax, jax.numpy as jnp
import t3toolbox.uniform_manifold as um
from t3toolbox.backend import ufv_operations, ufv_masking, common
np.random.seed(0)
t = um.UNIFORM_MANIFOLD.random_orthogonal((5,6,4), (2,3,2), (1,2,3,1), stack_shape=(2,))
v = t.variations.data
st = v[2:]
def a(x0, x1):  # today: multiply
    return ufv_masking.ufv_apply_variations_masks((x0, x1) + st)
def b(x0, x1):  # _zero_the_padding
    return ufv_operations._zero_the_padding(ufv_masking.ufv_apply_variations_masks, (x0, x1), st)
def c(x0, x1):  # host masks + where
    r = common._supercore_real_slots(ufv_masking.ufv_apply_variations_masks, (x0, x1), st)
    return tuple(jnp.where(m, x, jnp.zeros((), x.dtype)) for x, m in zip((x0, x1), r))
for f in (a, b, c):
    jx = jax.make_jaxpr(f)(*map(jnp.asarray, v[:2]))
    hlo = jax.jit(f).lower(*map(jnp.asarray, v[:2])).compile().as_text()
    print(f.__name__, 'jaxpr eqns', len(jx.jaxpr.eqns), 'consts', [np.shape(c) for c in jx.consts][:4], 'compiled HLO lines', len(hlo.splitlines()))
