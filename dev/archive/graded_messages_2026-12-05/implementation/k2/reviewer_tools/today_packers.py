# K2 reviewer (prenotes): what today's packers and readers do on the edge cases K2's packing.py must decide.
# Run on any tree that still has ut3_operations.pack_vectors / unpack_vectors (until K5):
#   PYTHONPATH=<repo> python -B today_packers.py
import dataclasses as dc
import numpy as np
import t3toolbox.backend.ut3_operations as uo

def run(label, f):
    try:
        out = f()
        desc = (type(out).__name__, getattr(out, 'shape', None), getattr(out, 'dtype', None)) \
            if not isinstance(out, tuple) else ('tuple', [getattr(a, 'shape', None) for a in out])
        print('%-58s -> %s' % (label, desc))
        return out
    except Exception as e:
        print('%-58s -> %s: %s' % (label, type(e).__name__, str(e)[:110]))

rng = np.random.default_rng(0)
ww = [rng.standard_normal((3, n)) for n in (4, 5, 6)]

print('== pack_vectors ==')
run('N below the largest width (N=5, widths 4,5,6)', lambda: uo.pack_vectors(ww, N=5))
run('N = 0', lambda: uo.pack_vectors(ww, N=0))
run('N negative (-1)', lambda: uo.pack_vectors(ww, N=-1))
run('N a float 6.0', lambda: uo.pack_vectors(ww, N=6.0))
run('N a numpy int64(7)', lambda: uo.pack_vectors(ww, N=np.int64(7)))
run('leading shapes disagree (W=(3,) vs (2,))', lambda: uo.pack_vectors([ww[0], ww[1][:2], ww[2]]))
run('ranks disagree ((3,4),(5,),(3,6))', lambda: uo.pack_vectors([ww[0], ww[1][0], ww[2]]))
jet = [rng.standard_normal((2, 3, 4)), rng.standard_normal((1, 3, 5)), rng.standard_normal((3, 3, 6))]
run('jet sizes differ by mode, len_P=1', lambda: uo.pack_vectors(jet, len_P=1))
run('jet sizes differ by mode, len_P=0 (forgotten)', lambda: uo.pack_vectors(jet))
run('len_P larger than ndim-1 (len_P=2 on (3,N))', lambda: uo.pack_vectors(ww, len_P=2))
run('len_P negative (-1)', lambda: uo.pack_vectors(ww, len_P=-1))
run('a list (as given)', lambda: uo.pack_vectors(list(ww)))
run('a generator', lambda: uo.pack_vectors(w for w in ww))
run('a dict {0:..,1:..,2:..}', lambda: uo.pack_vectors({i: w for i, w in enumerate(ww)}))
run('a single packed array (d,W,N)', lambda: uo.pack_vectors(np.zeros((3, 3, 6))))
run('python lists as members', lambda: uo.pack_vectors([w.tolist() for w in ww]))
run('0-d members', lambda: uo.pack_vectors([np.float64(1.0)] * 3))
run('d = 1', lambda: uo.pack_vectors([ww[0]]))
run('d = 0 (empty list)', lambda: uo.pack_vectors([]))
run('empty sample stack W=(0,)', lambda: uo.pack_vectors([np.zeros((0, n)) for n in (4, 5, 6)]))
run('a width 0 member (N_1 = 0)', lambda: uo.pack_vectors([ww[0], np.zeros((3, 0)), ww[2]]))
run('int members (an index-like)', lambda: uo.pack_vectors([np.arange(4), np.arange(5), np.arange(6)]))
run('dtypes mixed float32/float64', lambda: uo.pack_vectors([ww[0].astype(np.float32), ww[1], ww[2]]))
run('read-only member', lambda: uo.pack_vectors([np.broadcast_to(ww[0], (3, 4)), ww[1], ww[2]]))
try:
    import jax, jax.numpy as jnp
    out = run('jax beside numpy (mode 0 jax)', lambda: uo.pack_vectors([jnp.asarray(ww[0]), ww[1], ww[2]]))
    print('   type:', type(out).__module__)
    out = run('all jax', lambda: uo.pack_vectors([jnp.asarray(w) for w in ww]))
    run('under jit (all jax, N static)', lambda: jax.jit(lambda a, b, c: uo.pack_vectors([a, b, c], N=7))(*[jnp.asarray(w) for w in ww]))
except ImportError:
    print('jax absent')

print('== unpack_vectors ==')
P = uo.pack_vectors(ww, N=7)
run('widths (4,5,6) of N=7', lambda: uo.unpack_vectors(P, (4, 5, 6)))
out = run('a width 0 in the middle (4,0,6)', lambda: uo.unpack_vectors(P, (4, 0, 6)))
run('fewer widths than d (4,5)', lambda: uo.unpack_vectors(P, (4, 5)))
run('more widths than d (4,5,6,7)', lambda: uo.unpack_vectors(P, (4, 5, 6, 7)))
run('a width above N (4,5,9)', lambda: uo.unpack_vectors(P, (4, 5, 9)))
run('a negative width (4,-1,6)', lambda: uo.unpack_vectors(P, (4, -1, 6)))
run('a tuple given as packed', lambda: uo.unpack_vectors(tuple(ww), (4, 5, 6)))
u = uo.unpack_vectors(P, (4, 5, 6))
print('   views of the packed array (aliasing):', [np.shares_memory(a, P) for a in u])

print('== np.shape on objects with a .shape attribute ==')
@dc.dataclass(frozen=True)
class Wrapped:            # a stand-in for a frontend object carrying widths
    array: np.ndarray
    shape: tuple
w = Wrapped(P, (4, 5, 6))
print('np.shape(Wrapped) =', np.shape(w), ' np.ndim =', np.ndim(w), ' (array shape is', P.shape, ')')
@dc.dataclass(frozen=True)
class Sized:              # mode_sizes, not shape: what PackedVectors does
    array: np.ndarray
    mode_sizes: tuple
s = Sized(P, (4, 5, 6))
try:
    print('np.shape(Sized) =', np.shape(s), ' np.ndim =', np.ndim(s))
except Exception as e:
    print('np.shape(Sized) ->', type(e).__name__, e)
class Arrayish:
    def __init__(self, a): self.a = a
    def __array__(self, dtype=None, copy=None): return self.a
print('np.shape(__array__ object) =', np.shape(Arrayish(P)))
print('np.shape(list of arrays of different widths) ->', end=' ')
try:
    print(np.shape(list(ww)))
except Exception as e:
    print(type(e).__name__, str(e)[:80])
print('np.shape(list of equal-width arrays) =', np.shape([np.zeros((3, 4))] * 3), '(a list is read as an array!)')
