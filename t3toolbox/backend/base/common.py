# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Backend infrastructure: numpy/jax dispatch, array predicates, scans/maps, shared mixins.

``get_backend(is_uniform, use_jax) -> (xnp, xmap, xscan)`` selects the array module and loop
machinery; ``is_ndarray``/``is_jax_ndarray``/``tree_contains_jax`` are the type-inference
predicates behind the no-``use_jax``-parameter convention (dispatch is inferred from the input
arrays at the lowest level); ``ValueHashedMasks`` is the value-based hash/eq mixin that keeps a
rebuilt-but-identical mask holder on the same jit cache key.

``xcat``, ``xappend``, ``xprepend``, ``ragged_scan``, ``numpy_scan``, ``ragged_map``, ``numpy_map``,
``jitted``, ``readonly_mask_copies``, ``require_pads_cover`` and ``require_nonnegative`` are internal to the library.
"""
import os
import re
import numpy as np
import warnings
from types import ModuleType
from typing import Annotated, Any, BinaryIO, Callable, Dict, Hashable, Iterator, Optional, Sequence, Tuple, TypeVar, Union
import functools as ft
import dataclasses as dc
import weakref

from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'jax_available',
    #
    'NDArray',
    'RaggedOrUniform',
    'is_ndarray',
    'is_boolean_ndarray',
    'is_jax_ndarray',
    'is_numpy_ndarray',
    'to_jax',
    'jax_or_warn',
    'jitted',
    'to_numpy',
    #
    'ValueHashedMasks',
    'ValueHashedFields',
    'StaticSkeleton',
    'partition_static',
    'rebuild_static',
    'require_concrete_masks',
    'mask_numpy',
    'with_entry',
    'is_traced',
    'host_masks',
    'real_slots_first_order',
    'prefix_mask',
    #
    'jax_scan',
    'vary_alike',
    #
    'jax_map',
    #
    'get_backend',
    'xwhile',
    'tree_contains_jax',
    'ExplicitEquality',
    'tree_to_jax',
    'tree_to_numpy',
    'tree_block_until_ready',
    #
    'randn',
    #
    'save_core_families',
    'load_core_families',
]

jax_available = False
try:
    import jax.numpy as jnp
    import jax
    jax_available = True
except ImportError:
    pass  # jax is optional: numpy-only operation is a fully supported configuration
          # (probe `jax_available` or install the `t3toolbox[jax]` extra)

NDArray = np.ndarray
if jax_available:
    NDArray = Union[np.ndarray, jnp.ndarray]

RaggedOrUniform = TypeVar('RaggedOrUniform', Tuple[NDArray, ...], NDArray)
'''A per-site object in either of its two forms, ragged or uniform, the same form in and out.

Ragged is a tuple of ``d`` arrays (a list is accepted where a tuple is, and a tuple is returned); uniform is one array
with the site axis leading (a supercore, or packed vectors). A function annotated with it in several places takes
them all in one form and returns that form; mixed forms are a structural error.
:py:func:`~t3toolbox.backend.sampling.packing.form_of` tells the two apart (it calls the second ``'uniform'``).'''

is_ndarray: Callable[[object], bool] = lambda x: isinstance(x, np.ndarray)
if jax_available:
    is_ndarray = lambda x: (isinstance(x, np.ndarray) or isinstance(x, jnp.ndarray))


is_jax_ndarray: Callable[[object], bool] = lambda x: False
if jax_available:
    is_jax_ndarray = lambda x: isinstance(x, jnp.ndarray)


is_numpy_ndarray: Callable[[object], bool] = lambda x: isinstance(x, np.ndarray)


def is_boolean_ndarray(x: object) -> bool:
    if isinstance(x, np.ndarray):
        return np.issubdtype(x.dtype, np.bool_)
    else:
        return False

if jax_available:
    def is_boolean_ndarray(x: object) -> bool:
        if isinstance(x, jnp.ndarray):
            return jnp.issubdtype(x.dtype, jnp.bool_)
        elif isinstance(x, np.ndarray):
            return np.issubdtype(x.dtype, np.bool_)
        else:
            return False

_JAX_WARNED = set()


def jax_or_warn(what: str) -> bool:
    """The jax-absent policy: a request for jax (``use_jax=True``, ``to_jax``, ``use_jit=True``) on a machine
    without jax runs on numpy and WARNS, once per call site -- never an error (a project developed without
    jax on one machine and deployed with it on another must run unchanged on both), never silent (the old
    ``to_jax = np.array`` fallback). Returns ``jax_available``."""
    if not jax_available and what not in _JAX_WARNED:
        _JAX_WARNED.add(what)
        warnings.warn('%s: jax was requested but is not installed -- running on numpy instead. Install the '
                      't3toolbox[jax] extra for jax.' % what, RuntimeWarning, stacklevel=3)
    return jax_available


@ft.lru_cache(maxsize=None)
def jitted(
        fn:              Callable,              # module-level, so a stable object: a closure built per call would be compiled at every call
        static_argnums:  Tuple[int, ...] = (),
) -> Callable:
    """``jax.jit(fn, static_argnums=static_argnums)``, one wrapper per function: jax keeps the compiled programs on the wrapper, so they
    persist across calls."""
    import jax
    return jax.jit(fn, static_argnums=static_argnums)


def to_jax(
        x: Any,  # what jnp.array takes: an array, a number, a nested sequence of numbers
) -> NDArray:
    """``jnp.array(x)`` when jax is available; otherwise ``np.array(x)`` with a warning (see ``jax_or_warn``)."""
    return jnp.array(x) if jax_or_warn('to_jax') else np.array(x)

to_numpy: Callable[[Any], np.ndarray] = lambda x: np.array(x)


#


CarryType = TypeVar('CarryType')


def _common_length(
        xs:   Sequence[Union[Sequence[NDArray], NDArray]],  # nonempty
        who:  str,                                          # the calling function, for the message
) -> int:
    """The length shared by the sequences in ``xs``; a ``ValueError`` if they differ, as ``jax.lax.scan`` raises."""
    lengths = [len(x) for x in xs]
    if len(set(lengths)) > 1:
        raise ValueError('%s: the sequences have different lengths %s' % (who, lengths))
    return lengths[0]


def ragged_scan(
        f: Callable[
            [CarryType,
             Sequence[NDArray],       # len=num_inputs
             ],
            Tuple[
                CarryType,
                Sequence[NDArray],       # len=num_outputs
            ],
        ],
        init: CarryType,
        xs: Sequence[
            Union[
                Sequence[NDArray], # len=scan_length
                NDArray, # shape[0]=scan_length
            ]
        ], # len=num_inputs
) -> Tuple[
    CarryType,
    Tuple[
        Tuple[NDArray, ...], # len=scan_length
        ...
    ],  # len=num_outputs,
]:
    """Similar to jax.lax.scan, except for ragged-sized arrays
    https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html

    """
    scan_length = _common_length(xs, 'ragged_scan')
    carry = init

    ys_list = []
    for ii in range(scan_length):
        x = tuple([x[ii] for x in xs])
        carry, y = f(carry, x)

        if ii==0:
            ys_list = [[] for _ in range(len(y))]

        for l, elm in zip(ys_list, y):
            l.append(elm)

    return carry, tuple([tuple(y) for y in ys_list])


def numpy_scan(
        f: Callable[
            [CarryType,
             Sequence[NDArray],  # len=num_inputs
             ],
            Tuple[
                CarryType,
                Sequence[NDArray],  # len=num_outputs
            ],
        ],
        init: CarryType,
        xs: Sequence[
            Union[
                Sequence[NDArray],  # len=scan_length
                NDArray,  # shape[0]=scan_length
            ]
        ],  # len=num_inputs
) -> Tuple[
    CarryType,
    Tuple[
        NDArray, # shape[0]=scan_length
        ...
    ],  # len=num_outputs,
]:
    """Similar to jax.lax.scan, except returns numpy arrays instead of jax arrays.
    """
    xs_list = [list(x) for x in xs]
    carry, ys_list = ragged_scan(f, init, xs_list)
    ys = tuple([np.stack(y) for y in ys_list])
    return carry, ys


def ragged_map(
        f: Callable[
            [
                Sequence[NDArray],  # len=num_inputs
             ],
            Sequence[NDArray],  # len=num_outputs
        ],
        xs: Sequence[
            Union[
                Sequence[NDArray],  # len=map_length
                NDArray,  # shape[0]=map_length
            ]
        ],  # len=num_inputs
) -> Tuple[
    Tuple[NDArray, ...],  # len=map_length
    ...
]:  # len=num_outputs
    map_length = _common_length(xs, 'ragged_map')

    ys_list = []
    for ii in range(map_length):
        x = tuple([elm[ii] for elm in xs])
        y = f(x)

        if ii==0:
            ys_list = [[] for _ in range(len(y))]

        for l, elm in zip(ys_list, y):
            l.append(elm)

    return tuple([tuple(y) for y in ys_list])


def numpy_map(
        f: Callable[
            [
                Sequence[NDArray],  # len=num_inputs
             ],
            Sequence[NDArray],  # len=num_outputs
        ],
        xs: Sequence[
            Union[
                Sequence[NDArray],  # len=map_length
                NDArray,  # shape[0]=map_length
            ]
        ],  # len=num_inputs
) -> Tuple[
    NDArray,  # shape[0]=map_length
    ...
]:  # len=num_outputs,
    xs_list = [list(x) for x in xs]
    ys_list = ragged_map(f, xs_list)
    ys = tuple([np.stack(y) for y in ys_list])
    return ys


def _varying_axes(
        x: Any,         # an array
) -> frozenset:         # the names of the mesh axes over which its jax type lets it differ
    jax_type = jax.typeof(x)
    return jax_type.mat.varying if hasattr(jax_type, 'mat') else jax_type.vma       # vma: its name in an earlier jax


def vary_alike(
        tree:     Any,  # a tree of arrays
        *others:  Any,  # trees of arrays
) -> Any:               # tree, the same numbers
    """``tree``, typed as varying over the devices wherever any array of ``tree`` or of ``others`` is.

    Inside ``jax.shard_map`` jax types each value by the mesh axes over which it may differ from device to device, and a
    scan must return its carry in the type it came in with. A carry that starts from a constant is the same on all the
    devices, and after a step that reads a device's own data it is not, so its start is marked here. Outside ``shard_map``,
    and on a jax without these types (0.4.30), nothing changes.
    """
    if not jax_available or not hasattr(jax.lax, 'pcast'):
        return tree
    axes = frozenset().union(*map(_varying_axes, jax.tree_util.tree_leaves((tree, others))))
    if not axes:
        return tree
    return jax.tree_util.tree_map(
        lambda x: jax.lax.pcast(x, tuple(sorted(axes - _varying_axes(x), key=str)), to='varying'), tree)


jax_scan = numpy_scan
jax_map = numpy_map
if jax_available:
    def jax_scan(
            f:     Callable[[Any, Any], Tuple[Any, Any]],   # (carry, x) -> (carry, y), trees of arrays
            init:  Any,                                     # the first carry
            xs:    Any,                                     # a tree of arrays, all of shape[0]=scan_length
    ) -> Tuple[Any, Any]:                                   # the last carry; the tree of y, each array stacked
        """``jax.lax.scan``, which may also run inside ``jax.shard_map`` from a constant start (:py:func:`vary_alike`)."""
        return jax.lax.scan(f, vary_alike(init, xs), xs)

    _jax_map_adapters = weakref.WeakKeyDictionary()   # body -> its scan adapter (see jax_map)

    def _jax_map_adapter(f: Callable) -> Callable:  # x -> y, as the body of a scan: (carry, x) -> (carry, y)
        f_ref = weakref.ref(f)      # the adapter must NOT strongly reference f: it is the VALUE in a
                                    # WeakKeyDictionary keyed on f, so a strong ref would make every
                                    # entry immortal and pin each throwaway body (and its arrays).

        def g(carry, x):
            return carry, f_ref()(x)
        return g

    def jax_map(
            f:   Callable[[Any], Any],  # x -> y, trees of arrays; as ragged_map's in the library
            xs:  Any,                   # a tree of arrays, all of shape[0]=map_length
    ) -> Any:  # the tree of y, each array stacked: shape[0]=map_length
        """``jax.lax.map`` with a per-body cached scan adapter.

        ``lax.map`` is a ``scan`` that builds a FRESH ``lambda _, x: ((), f(x))`` every call, and
        ``scan`` keys its trace/compile cache on that lambda's identity -- so ``lax.map`` recompiles on
        every call however stable ``f`` is, which no amount of hoisting at the call sites can fix
        (:doc:`/contributor/scan_body_principles`). Reusing one adapter per ``f`` restores the hit, so a
        module-level body compiles once, as it already does under ``xscan``.

        The keys are weak so the cache discriminates by itself: a module-level body outlives the process
        and keeps its entry, while a body still built inline dies with the call and takes its entry --
        and everything it closed over -- with it.

        ``batch_size`` is deliberately unsupported: nothing in the library passes it, and it selects a
        chunked-``vmap`` strategy rather than the sequential ``scan`` the memory-lean sampling paths
        depend on.
        """
        try:
            g = _jax_map_adapters.get(f)
        except TypeError:                       # not weak-referenceable -- fall back, uncached
            return jax.lax.map(f, xs)
        if g is None:
            g = _jax_map_adapter(f)
            _jax_map_adapters[f] = g
        return jax.lax.scan(g, (), xs)[1]


def get_backend(
        is_uniform:  bool,
        use_jax:     bool,
) -> Tuple[
    ModuleType,  # xnp: numpy or jax.numpy
    Callable,    # xmap(f, xs): ragged_map, numpy_map or jax_map
    Callable,    # xscan(f, init, xs): ragged_scan, numpy_scan or jax_scan
]:
    if is_uniform:
        if use_jax:
            xmap = jax_map
            xscan = jax_scan
        else:
            xmap = numpy_map
            xscan = numpy_scan
    else:
        xmap = ragged_map
        xscan = ragged_scan

    if use_jax and not jax_or_warn('get_backend(use_jax=True)'):
        use_jax = False                       # jax absent: numpy, with the one-time warning
        xmap, xscan = (numpy_map, numpy_scan) if is_uniform else (ragged_map, ragged_scan)
    if use_jax:
        xnp = jnp
    else:
        xnp = np

    return xnp, xmap, xscan


def xwhile(
        cond:        Callable[[CarryType], Union[bool, NDArray]],  # loop while True; a 0-d bool, traced under jit
        body:        Callable[[CarryType], CarryType],             # keeps the structure and the leaf shapes
        init_state:  CarryType,                                    # the loop-carried state, a pytree
        use_jit:     bool = False,                                 # True + jax state -> jax.lax.while_loop; else Python's
) -> CarryType:  # the first state where cond is False
    """Data-dependent ``while`` with the numpy / eager-jax / jit dispatch -- the ``xscan`` precedent for a
    ``while``. With ``use_jit`` and a jax state it compiles via ``jax.lax.while_loop``; otherwise (numpy,
    eager jax, or jax not installed) it runs ``while bool(cond(state)): state = body(state)``, so it works
    on every backend and **silently falls back to eager** when jit is unavailable. Write ``cond``/``body``
    backend-agnostically (``cond`` returns a 0-d boolean; ``body`` uses ``xnp.where``, not Python branches)
    so the SAME pair drives both paths."""
    if use_jit and jax_available and tree_contains_jax(init_state):
        import jax
        return jax.lax.while_loop(cond, body, init_state)
    state = init_state
    while bool(cond(state)):
        state = body(state)
    return state


def xcat(
        x: Union[
            Annotated[Sequence[NDArray], Spec(len='a', elm_shape='Ex[i]')], Annotated[NDArray, Spec(shape='(a,)+E')]
        ],
        y: Union[
            Annotated[Sequence[NDArray], Spec(len='b', elm_shape='Ey[i]')], Annotated[NDArray, Spec(shape='(b,)+E')]
        ],  # in x's form, members with as many axes as x's
) -> Union[
    Annotated[Tuple[NDArray, ...], Spec(len='c', elm_shape='Ez[i]')], Annotated[NDArray, Spec(shape='(c,)+E')]
]:  # c = a + b: the elements of x, then those of y
    """Join two arrays on their first axis, or two sequences of arrays as one tuple (a list is taken as a tuple is).
    The members of two sequences have one number of axes (Tucker cores with Tucker cores, TT cores with TT cores); an
    empty sequence joins any. Mixed forms, and a string, raise a ``TypeError``.
    """
    p = match_types(xcat, locals())
    if is_ndarray(x) != is_ndarray(y):
        raise TypeError('xcat: x is a %s and y a %s; give two arrays, or two sequences'
                        % (type(x).__name__, type(y).__name__))
    if is_ndarray(x):
        if is_jax_ndarray(x) or is_jax_ndarray(y):
            return jnp.concatenate([x, y], axis=0)
        else:
            return np.concatenate([x, y], axis=0)

    if p['a'] and p['b'] and len(p['Ex'][0]) != len(p['Ey'][0]):
        raise ValueError('xcat: the members of y have %d axes and those of x %d; the members of the two sequences '
                         'have one number of axes.' % (len(p['Ey'][0]), len(p['Ex'][0])))
    return tuple(x) + tuple(y)


def xappend(
        S:  RaggedOrUniform,  # an array, or a tuple or a list
        x:  NDArray,          # a slice of S (S an array) or an element (S a sequence)
) -> RaggedOrUniform:  # S with x appended: one array, or a tuple
    """Append slice to array or element to sequence
    """
    if is_ndarray(S):
        if not is_ndarray(x):
            raise TypeError('expected an ndarray, got %s' % type(x).__name__)
        if is_jax_ndarray(S) or is_jax_ndarray(x):
            return jnp.concatenate([S, x.reshape((1,)+x.shape)], axis=0)
        else:
            return np.concatenate([S, x.reshape((1,)+x.shape)], axis=0)

    if not isinstance(S, Sequence):
        raise TypeError('expected a sequence, got %s' % type(S).__name__)

    if len(S) == 0:
        return (x,)
    else:
        return tuple(S) + (x,)


def xprepend(
        x:  NDArray,          # a slice of S (S an array) or an element (S a sequence)
        S:  RaggedOrUniform,  # an array, or a tuple or a list
) -> RaggedOrUniform:  # S with x prepended: one array, or a tuple
    """Prepend slice to array or element to sequence
    """
    if is_ndarray(S):
        if not is_ndarray(x):
            raise TypeError('expected an ndarray, got %s' % type(x).__name__)
        if is_jax_ndarray(S) or is_jax_ndarray(x):
            return jnp.concatenate([x.reshape((1,)+x.shape), S], axis=0)
        else:
            return np.concatenate([x.reshape((1,)+x.shape), S], axis=0)

    if not isinstance(S, Sequence):
        raise TypeError('expected a sequence, got %s' % type(S).__name__)

    if len(S) == 0:
        return (x,)
    else:
        return (x,) + tuple(S)



def randn(
        *args:    int,   # the shape, one integer for each axis
        use_jax:  bool,  # constructor: no array inputs, so the flag chooses the output type
) -> NDArray:
    if use_jax and jax_or_warn('randn(use_jax=True)'):
        return jnp.array(np.random.randn(*args)) # should convert this to pure jax
    else:
        return np.random.randn(*args)


def tree_contains_jax(
        T: Any,  # a tree of nested tuples and lists; anything else is a leaf
) -> bool:
    if isinstance(T, Sequence) and not isinstance(T, (str, bytes)):       # str IS a Sequence of strs:
        return any([tree_contains_jax(t) for t in T])                     # treat it as a leaf, not a
    return is_jax_ndarray(T)                                              # branch


def tree_to_jax(
        T: Any,  # a tree of nested tuples and lists; its leaves arrays or numbers
) -> Any:  # the same tree, every leaf an array (a number too)
    """Move every array leaf of a pytree (nested tuples/lists of arrays) onto jax, preserving the tree
    structure; leaves already jax are a no-op (``jnp.asarray``). Numpy ``float64`` leaves become jax
    ``float32`` unless jax x64 is enabled -- the caller opts into jax precision. Without jax: numpy leaves
    and a one-time warning (the jax-absent policy, :py:func:`jax_or_warn`)."""
    if isinstance(T, Sequence) and not isinstance(T, (str, bytes)):       # str = a leaf
        return type(T)(tree_to_jax(t) for t in T)   # preserve list-vs-tuple
    return jnp.asarray(T) if jax_or_warn('tree_to_jax') else np.asarray(T)


def tree_to_numpy(
        T: Any,  # a tree of nested tuples and lists; its leaves arrays or numbers
) -> Any:  # the same tree, every leaf a numpy array (a number too)
    """Move every array leaf of a pytree (nested tuples/lists of arrays) to numpy, keeping the tree and each leaf's
    dtype: the way back from :py:func:`tree_to_jax`."""
    if isinstance(T, Sequence) and not isinstance(T, (str, bytes)):       # str = a leaf
        return type(T)(tree_to_numpy(t) for t in T)
    return np.asarray(T)


def tree_block_until_ready(
        tree: Any,  # any pytree: jax / numpy arrays, Python scalars, None, registered dataclasses
) -> None:
    """Wait until every jax array in ``tree`` is computed: ``jax.block_until_ready(tree)`` when a leaf is a jax
    array; otherwise nothing (numpy is synchronous). jax dispatches asynchronously, so a host clock read right after
    a jax call measures the dispatch, not the work; a timer calls this at its boundaries. Eager only: a traced leaf
    has nothing to wait for."""
    if jax_available and any(is_jax_ndarray(leaf) for leaf in jax.tree_util.tree_leaves(tree)):
        jax.block_until_ready(tree)


def save_core_families(
        file:      Union[str, os.PathLike, BinaryIO],  # path or open file object to write the .npz to
        families:  Sequence[Sequence[NDArray]],        # sequence of core-families, each a sequence of arrays
        kind:      Optional[str] = None,               # the name of what is saved (a class name), recorded in the file
) -> None:
    """Save a sequence of core-families (each a sequence of arrays) to a ``.npz`` file.

    Uses ``'f{family_index}_{core_index}'`` keys so :py:func:`load_core_families` can regroup them, and records
    ``kind`` under the key ``'kind'`` when given. ``np.savez`` adds ``.npz`` to a file name without it. Shared by the
    frontend ``save`` methods.

    A file holds one object: a second one saved into the same open file hides the first from :py:func:`load_core_families`, because a
    ``.npz`` file is a zip archive, which is found from its end.
    """
    arrays = {'f%d_%d' % (fi, ci): np.asarray(c) for fi, fam in enumerate(families) for ci, c in enumerate(fam)}
    if kind is not None:
        arrays['kind'] = np.asarray(kind)
    np.savez(file, **arrays)


def _name_as_saved(
        file: Union[str, os.PathLike, BinaryIO],
) -> Union[str, BinaryIO]:
    """The file that ``np.savez(file)`` writes: a name gets ``.npz`` added unless it ends in it. An open file is itself."""
    if not isinstance(file, (str, os.PathLike)):
        return file
    name = os.fspath(file)
    return name if name.endswith('.npz') else name + '.npz'


def load_core_families(
        file:  Union[str, os.PathLike, BinaryIO],  # path or open file object to read the .npz from
        kind:  Optional[str] = None,               # the name the file must record; None: whatever it records, or nothing
) -> Tuple[
    Tuple[np.ndarray, ...],  # one core-family per element
    ...,
]:
    """Inverse of :py:func:`save_core_families`: load a ``.npz`` file into a tuple of core-families.

    The number of families is inferred from the highest ``'f{fi}_...'`` key; each family is returned
    as a tuple of arrays ordered by core index. With ``kind``, a file that records another kind, or none, raises
    ``ValueError``. So does a ``.npz`` file that the library did not write. A file name gets ``.npz`` added unless it
    ends in it, as in ``save``, so the name given to ``save`` loads.
    """
    npz = np.load(_name_as_saved(file))
    keys = [k for k in npz.files if k != 'kind']
    if not keys or not all(re.fullmatch(r'f\d+_\d+', k) for k in keys):
        raise ValueError('load_core_families: the file is not one that the library wrote; its arrays are named %s' % keys)
    if kind is not None and 'kind' not in npz.files:
        raise ValueError('load_core_families: the file does not say what it holds, and a saved %s is asked for: its kind of object is not recorded' % kind)
    if kind is not None and str(npz['kind']) != kind:
        found = str(npz['kind'])
        then = ', then convert it with from_t3' if (found, kind) == ('TuckerTensorTrain', 'UniformTuckerTensorTrain') else ''
        wanted = 'uniform T3' if kind == 'UniformTuckerTensorTrain' else kind
        raise ValueError('the file holds a saved %s, not a %s; load it with %s.load%s' % (found, wanted, found, then))
    num_families = 1 + max(int(k.split('_', 1)[0][1:]) for k in keys)
    def fam(fi):
        ks = sorted((k for k in keys if k.startswith('f%d_' % fi)),
                    key=lambda k: int(k.split('_', 1)[1]))
        return tuple(npz[k] for k in ks)
    return tuple(fam(fi) for fi in range(num_families))


def saved_kind(
        file: Union[str, os.PathLike, BinaryIO],  # path or open file object, as load_core_families; an open one is left where it was
) -> Optional[str]:  # the name recorded in the file; None if there is none
    """What a file of :py:func:`save_core_families` says it holds."""
    if isinstance(file, (str, os.PathLike)):
        with np.load(_name_as_saved(file)) as npz:
            return str(npz['kind']) if 'kind' in npz.files else None
    at = file.tell()
    npz = np.load(file)
    kind = str(npz['kind']) if 'kind' in npz.files else None
    file.seek(at)
    return kind


def readonly_mask_copies(
        masks: Sequence[NDArray],  # bool
) -> Tuple[NDArray, ...]:  # HOST bool, the shapes of masks
    """Defensive READ-ONLY numpy copies of a mask tuple, for storage in value-hashed aux objects:
    an aliased writeable caller array mutated in place would leave a stale cached jit key."""
    out = []
    for m in masks:
        c = np.array(m, copy=True)
        c.setflags(write=False)
        out.append(c)
    return tuple(out)


class ExplicitEquality:
    """Mixin making ``==`` a directed error and the class unhashable: equality must be EXPLICIT.

    The library's equality rule (ruled 2026-08-24): **hash/eq belongs to the
    jit-cache-key objects only** (the aux_data family -- mask holders, geometries, sampling kinds --
    which hash by VALUE because their equality decides compiled-program reuse). Every runtime
    array-carrying class (trains, weights, frames, coordinates, tangents) instead REFUSES ``==``:
    the arithmetic dunders act on the represented mathematical objects, but Python's ``==`` carries
    container/hashing/bool obligations no float-representation equality can honestly satisfy --
    exact mathematical equality is not a well-posed float predicate for implicit representations
    (two representations of the same tensor differ in the last ulp), and a tolerance-based ``==``
    is not an equivalence relation. So the user says which equality they mean:

    - ``a.allclose(b[, rtol=, atol=])`` -- numerical equality, per stack element (each class says of
      what: a tensor, a vector, or the stored cores of a frame);
    - ``a.corewise_equal(b)``, where a class has it -- bitwise equality of the stored representation
      (of a uniform object: its masks, and its supercores on the real slots; the padding is not
      compared); elsewhere ``np.array_equal`` on the arrays of ``.data``;
    - ``a is b`` -- object identity (``x == x`` is True via the identity fast path).

    A class that is compared by functions, not by these methods, names them in ``_compare_with``, and the error shows that.

    Consequences: instances are **unhashable** (no dict keys / sets -- key by ``id(obj)`` and keep
    the object alive, as for numpy arrays), and ``x in list`` works only up to the first non-
    identical element (Python's containment calls ``==``). Subclasses must be
    ``@dataclass(frozen=True, eq=False)`` so this ``__eq__`` stands.
    """

    _compare_with = None  # the calls that compare two of the class, in words, where they are not methods

    def __eq__(self, other: object) -> bool:  # True for the object itself; otherwise raises
        if self is other:
            return True
        if self._compare_with is not None:
            raise TypeError('%s does not define ==: say which equality you mean. %s; `a is b` is object identity. (Unhashable for the same reason -- key '
                            'by id(obj) if you must.)' % (type(self).__name__, self._compare_with))
        bitwise = ('a.corewise_equal(b) compares the stored representation bitwise (a uniform object\'s real '
                   'slots)' if hasattr(type(self), 'corewise_equal') else
                   'np.array_equal on the arrays of a.data and b.data compares the stored arrays bitwise')
        raise TypeError(
            '%s does not define ==: say which equality you mean. a.allclose(b[, rtol=, atol=]) '
            'compares numerically, per stack element; %s; `a is b` is object '
            'identity. (Unhashable for the same reason -- key by id(obj) if you must.)'
            % (type(self).__name__, bitwise))

    __hash__ = None


def ranks_in_words(
        mask: Annotated[NDArray, Spec(tags='bool', shape='(k,)+C+(w,)')],  # of k edges
) -> str:  # '[2 1-3 2]': a rank for each edge, or the range of its ranks over the stack; '[3 traced]' where the mask of 3 edges is traced
    if is_traced(mask):
        return '[%d traced]' % mask.shape[0]
    ends = [(int(row.min()), int(row.max())) if row.size else (0, 0) for row in np.asarray(mask).sum(axis=-1)]
    return '[%s]' % ' '.join('%d' % low if low == high else '%d-%d' % (low, high) for low, high in ends)


def _rebuilt(
        cls:     type,               # a pytree class whose constructor checks the structure
        leaves:  Sequence[object],   # the leaves jax rebuilds it from (tree_leaves of its children)
        fields:  Dict[str, object],  # the constructor's arguments, by name
) -> object:  # an instance of cls
    '''A pytree's unflatten that checks every real rebuild. jax rebuilds a pytree from placeholder leaves to read its
    structure (older versions on every ``vmap``, newer ones when an ``in_axes`` does not match), which a checking
    constructor would refuse; so the fields are set unchecked only when every leaf is one of jax's placeholders, a
    bare ``object()`` or jax's own ``PytreeLeaf`` (read by its name, not imported). Any other rebuild, a ``tree_map``
    among them, goes through the constructor.'''
    if leaves and all(type(leaf) is object or (type(leaf).__name__ == 'PytreeLeaf'
                                              and type(leaf).__module__.startswith('jax')) for leaf in leaves):
        obj = object.__new__(cls)
        for name, value in fields.items():
            object.__setattr__(obj, name, value)
        return obj
    return cls(**fields)


class ValueHashedMasks:
    """Mixin giving uniform-layer mask holders VALUE-based ``__hash__``/``__eq__`` over mask content.

    Why this matters (PERFORMANCE, not cosmetics): a mask holder rides as jax ``aux_data``, so its
    ``__hash__``/``__eq__`` are part of the jit compilation cache key. Identity hash/eq (the bare
    ``@dataclass(eq=False)`` default) makes a fresh-but-array-identical holder a NEW key -> jit
    RECOMPILES. In a manifold-optimization loop the orthogonal frame is rebuilt every iteration (via
    ``ut3_orthogonal_representations``), producing fresh holders whose rank structure is identical;
    identity hashing would recompile every step, dwarfing the actual compute -- the opposite of the
    uniform layer's whole point. Value-based hash/eq makes the cache key reflect the rank STRUCTURE:
    identical structure -> cache hit (no recompile); genuinely different structure -> recompile (correct).
    See ``docs/contributor/uniform_pytree_composition.md``.

    Subclasses must be ``@dataclass(frozen=True, eq=False)`` and expose ``.data`` as a tuple of the
    (HOST numpy, concrete) mask arrays. The content hash is cached (the holder is frozen/immutable); eq
    short-circuits on identity, then compares the same key (shape, dtype and bytes of each mask).
    """

    @ft.cached_property
    def _content_key(self) -> Tuple[Tuple[Tuple[int, ...], str, bytes], ...]:  # (shape, dtype, bytes) of each mask
        # shape + dtype + bytes: the ONE key both __hash__ and __eq__ use, so the hash/eq contract
        # (a == b => hash(a) == hash(b)) holds BY CONSTRUCTION -- the old pair (bytes-based hash,
        # dtype-blind array_equal eq that also zip-truncated) could disagree.
        if is_traced(self.data):
            raise TypeError('%s: traced masks have no values, so they are not hashed or compared' % type(self).__name__)
        return tuple((m.shape, m.dtype.str, m.tobytes()) for m in map(np.asarray, self.data))

    def __hash__(self) -> int:
        return hash(self._content_key)

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(other) is not type(self):
            return NotImplemented
        return self._content_key == other._content_key


class ValueHashedFields:
    """Mixin giving a frozen dataclass VALUE-based ``__hash__``/``__eq__`` over **all** its fields,
    with numpy arrays compared by CONTENT rather than by identity.

    The generalization of :py:class:`ValueHashedMasks` (which value-hashes one designated ``.data``
    tuple of masks) to a dataclass whose *parameters are its fields*. Both exist for the same reason:
    the object rides as jax ``aux_data``, so its ``__hash__``/``__eq__`` are part of the jit
    compilation cache key, and identity semantics make a rebuilt-but-identical object a NEW key ->
    jit RECOMPILES. A geometry rebuilt at each rank-continuation level, or a batch's kind and jet shape rebuilt at
    each outer step, must be the SAME cache key when its parameters are the same.

    Use it instead of the dataclass ``eq=True`` default whenever a field may hold a numpy array
    (``eq=True`` would raise "truth value of an array is ambiguous"), and instead of ``eq=False``
    whenever the object is a jit aux (identity semantics recompile). Subclasses must be
    ``@dataclass(frozen=True, eq=False)``.

    The alternative this replaces is a hand-maintained parallel ``identity`` tuple restating the
    fields -- correct while someone keeps it in sync, silently identity-based for a user-built object
    that omits it. Here the fields ARE the key, so there is nothing to keep in sync.
    """

    @staticmethod
    def _value_key(v: Any) -> Hashable:
        """A hashable, value-equal key for one field: arrays by (shape, dtype, bytes); tuples/lists
        recursively; anything else by itself (it must already hash by value)."""
        if isinstance(v, np.ndarray):
            return ('__array__', v.shape, v.dtype.str, v.tobytes())
        if is_ndarray(v):
            raise TypeError(
                'a ValueHashedFields field holds a non-numpy array (%s): aux fields must be HOST '
                'data -- a device array belongs in the traced leaves, not the jit cache key' % type(v).__name__)
        if isinstance(v, (tuple, list)):
            return tuple(ValueHashedFields._value_key(x) for x in v)
        return v


    def require_parameters_are_fields(self) -> None:
        """Reject a parameter that was stashed on the instance instead of declared as a **field**.

        The value identity is built from ``dc.fields(self)``, so anything else an instance carries is
        invisible to it -- two objects that differ only in such a value compare EQUAL, and since these
        objects are jax ``aux_data`` one of them silently receives the other's compiled program. That
        makes "parameters are fields" a correctness rule, not a style preference, and this turns the
        three ways of breaking it (a hand-written ``__init__``, a bare class attribute assigned per
        instance, a class that forgot its ``@dataclass`` decorator) into a construction-time error.

        Called at the first hash or ``==`` (:py:attr:`_fields_key`). Values cached by ``functools.cached_property`` also live in
        ``__dict__`` by design and are skipped -- they are derived, never parameters."""
        declared = {f.name for f in dc.fields(self)}
        cached = {name for cls in type(self).__mro__
                  for name, attr in vars(cls).items() if isinstance(attr, ft.cached_property)}
        stray = set(self.__dict__) - declared - cached
        if stray:
            raise TypeError(
                "%s carries %s outside its dataclass fields. Parameters must be declared as fields: the "
                "value identity (and hence the jax compilation cache key) is built from the fields alone, "
                "so an instance attribute set some other way is invisible to it and two differently "
                "parameterized objects would compare equal -- one would silently get the other's compiled "
                "program. Declare it as an annotated field on a @dataclass(frozen=True, eq=False) class."
                % (type(self).__name__, ', '.join(sorted(repr(k) for k in stray))))

    @ft.cached_property
    def _fields_key(self) -> Tuple[Hashable, ...]:  # one key for each field
        # Checked HERE, not in __post_init__: a hand-written __init__ sets its attributes AFTER calling
        # the dataclass __init__ (which is what runs __post_init__), so at that point there is nothing to
        # see. First hash/eq is both late enough to catch it and exactly the moment it would do harm.
        self.require_parameters_are_fields()
        return tuple(self._value_key(getattr(self, f.name)) for f in dc.fields(self))

    def __hash__(self) -> int:
        return hash((type(self), self._fields_key))   # type included: field-free siblings must not collide

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(other) is not type(self):
            return NotImplemented
        return self._fields_key == other._fields_key



@dc.dataclass(frozen=True, eq=False)
class StaticSkeleton(ValueHashedFields):
    """The static half of a partitioned data tuple -- tree shape plus the static values, hashed by value
    so it can ride as jax ``aux_data``. Produced by :py:func:`partition_static`."""
    tree: Any = ()


def _is_static_leaf(x: object) -> bool:
    """Whether a leaf is STATIC STRUCTURE rather than traced data, per the uniform layer's contract.

    Two cases, and only two: a Python ``int``/``bool`` (a shape entry, an axis count) and a **host numpy
    boolean array** (a rank mask). Masks are always host numpy by construction and never traced
    (``docs/uniform_masks_vs_ranks.md``); a jax boolean array is therefore NOT a mask and stays traced,
    and an integer numpy *array* (the ``entries`` index sample) is data and stays traced too."""
    if isinstance(x, (bool, int)) and not isinstance(x, np.ndarray):
        return True
    return isinstance(x, np.ndarray) and x.dtype == np.bool_


def partition_static(
        tree: Any,  # a tuple/list tree of arrays and static structure (a frame's .data, a frame sweep, ...)
) -> Tuple[
    Tuple[Any, ...],  # the dynamic leaves, in traversal order -- the jax pytree children
    StaticSkeleton,   # the tree shape + static values -- the jax pytree aux_data
]:
    """Split a raw backend data tuple into what jax should TRACE and what it must keep STATIC.

    Backend data tuples mix both -- a uniform frame is ``(4 supercores, shape, masks)`` -- and a bare
    tuple is a jax pytree whose every element is a leaf, so flattening one naively traces the masks and
    the shape. That raises (``require_concrete_masks``) or silently produces a program that cannot do
    host-integer shape arithmetic. The frontend avoids it by giving ``UT3Frame`` a registered pytree with
    the masks as aux; the backend keeps plain tuples, so the split happens here instead.

    Round-trips exactly through :py:func:`rebuild_static`."""
    dynamic = []
    skeleton = _split_static(tree, dynamic)    # must run BEFORE tuple(dynamic) -- it is what fills it
    return tuple(dynamic), StaticSkeleton(skeleton)


# The two walks are module functions that take their state as an argument, and not closures: a nested function that
# calls itself holds itself, and with it the list of arrays, in a reference cycle, which only Python's collector
# frees. A model's arrays then outlived the model (seen on a GPU: fits over their memory budget).
def _split_static(
        node:     Any,   # a tuple/list tree, or a leaf
        dynamic:  list,  # the dynamic leaves met so far; appended to
) -> Tuple[str, Any]:    # the skeleton of node
    if isinstance(node, (tuple, list)):
        return ('list' if type(node) is list else 'tuple', tuple(_split_static(e, dynamic) for e in node))
    if _is_static_leaf(node):
        return ('static', node)
    dynamic.append(node)
    return ('dynamic', None)


def _join_static(
        node:    Tuple[str, Any],  # a skeleton, as _split_static makes it
        leaves:  Iterator[Any],    # the dynamic leaves, in traversal order; advanced
) -> Any:                          # the tree
    tag, payload = node
    if tag == 'static':
        return payload
    if tag == 'dynamic':
        return next(leaves)
    rebuilt = [_join_static(e, leaves) for e in payload]
    return rebuilt if tag == 'list' else tuple(rebuilt)


def rebuild_static(
        dynamic:   Sequence[Any],   # the dynamic leaves from partition_static (or their traced/updated twins)
        skeleton:  StaticSkeleton,  # the matching skeleton
) -> Any:  # the tuple/list tree
    """Reassemble the tuple tree :py:func:`partition_static` split, substituting ``dynamic`` in order."""
    return _join_static(skeleton.tree, iter(dynamic))


def mask_numpy(
        *masks: Any,  # masks, or ranks counted from masks: arrays, or trees of them
) -> ModuleType:  # jax.numpy if one of them is on jax, traced or not; else numpy
    """What computes with masks: masks held on the host stay there, also beside supercores on jax, and are constants of a compiled program; masks on jax are
    data, and one program serves all their values."""
    return jnp if tree_contains_jax(masks) else np


def is_traced(
        tree: Any,  # an array, or a tree of arrays
) -> bool:  # whether one of them is a jax tracer: under jax.jit, known by its shape and dtype only
    return jax_available and any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(tree))


def host_masks(
        masks:     Sequence[NDArray],  # numpy, or jax with known values
        who:       str,                # the caller, for the message
        argument:  str = 'masks',      # what it calls them
) -> Tuple[NDArray, ...]:  # numpy
    """The masks on the host, for a function that needs their values: one that makes ragged cores, whose sizes are the ranks, or writes a file. Traced masks have
    no values, ``TypeError``."""
    if is_traced(tuple(masks)):
        raise TypeError('%s: %s holds a traced value, and the result depends on which slots are real in a way that jax.jit cannot compile (the ranks are sizes '
                        'of its arrays, or are read here). Call it outside jax.jit, or close over the masks as constants.' % (who, argument))
    return tuple(np.asarray(m) for m in masks)


def real_slots_first_order(
        mask: Annotated[NDArray, Spec(tags='bool', shape='stack+(n,)')],
) -> Annotated[NDArray, Spec(tags='int', shape='stack+(n,)')]:  # the slots of each row: the real ones in their order, then the others
    if is_jax_ndarray(mask):
        return jnp.argsort(~mask, axis=-1)          # stable by default
    return np.argsort(~mask, axis=-1, kind='stable')


def with_entry(
        a:      NDArray,             # a mask, or an array of ranks
        index:  int,                 # along the first axis
        value:  Union[bool, NDArray],
) -> NDArray:  # a copy of a, with value at a[index]
    if is_jax_ndarray(a) or is_jax_ndarray(value):
        return jnp.asarray(a).at[index].set(value)
    a = np.array(a)
    a[index] = value
    return a


def require_concrete_masks(
        *masks: NDArray,  # HOST bool, static -- the uniform structure masks (must NOT be traced)
) -> None:
    """Guard the uniform-mask contract: masks are concrete host (numpy) arrays, never jax tracers.

    Under jit any ``jnp`` op on a mask returns a tracer, which breaks the layer two ways: host-int
    shape/rank extraction (``int(mask.sum())``) raises ``ConcretizationTypeError``, and recomputed masks
    leak as tracers into the (value-hashed) output ``aux_data`` -- silently invalid.
    So a traced mask here means the masks were passed *among* the traced jit args; the fix is functional,
    not numerical (raise, per the structural-vs-numerical philosophy). See
    ``docs/contributor/uniform_pytree_composition.md``.

    Infrastructure, not part of the ``ut3_*`` family (``docs/naming_conventions.md``): it guards the mask
    representation itself, so it serves every uniform object -- plain, frame, coordinates, and weights.
    """
    if not jax_available:
        return
    for m in masks:
        if isinstance(m, jax.core.Tracer):
            raise ValueError(
                'uniform masks must be concrete host (numpy) arrays, but a traced mask was seen -- you '
                'likely jitted a backend function with the masks among the traced args. Close over the '
                'masks as constants and trace only the supercores (the masks are static structure). '
                'See docs/contributor/uniform_pytree_composition.md.')


def prefix_mask(
        ranks: Union[
            Annotated[NDArray, Spec(tags='int', shape='stack')], Annotated[Sequence[int], Spec(len='k')]
        ],  # the real extents, a sequence of ints read as an array
        pad: int,  # padded width of the edge
) -> Annotated[NDArray, Spec(tags='bool', shape='stack+(pad,)')]:
    """Boolean prefix indicator: slot ``j`` is real iff ``j < rank`` -- the canonical (prefix) form.

    The shared primitive under every prefix structure in the uniform layer: the rank edge masks
    (``ut3_make_masks`` / ``ufv_make_frame_masks``), the physical shape mask rebuilt from the static
    ``shape`` ints, the orthogonalization rank recurrences, and the weight layer's edge masks.

    It is deliberately **neutral** -- it belongs to neither the masking layer nor the weighting layer.
    Masks are boolean *structure*; weights are float *parameters* (opposite jax treatment: static aux vs
    traced leaf -- ``docs/contributor/uniform_rank_masks_rationale.md``). Both legitimately need prefix
    indicators, but the weighting layer must never route its *operations* through the masking layer, so
    the shared mechanics live here and each side calls this (``docs/contributor/weighted_internals.md``, "Masking and weighting are kept apart").

    Ranks on the host give a mask on the host, a constant of a compiled program; ranks on jax give a mask on jax, traced if they are.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.base.common import prefix_mask
    >>> prefix_mask(np.array([2, 3]), 4).astype(int).tolist()   # per-edge ranks -> (2, 4) prefix rows
    [[1, 1, 0, 0], [1, 1, 1, 0]]
    >>> prefix_mask(np.array(1), 3).astype(int).tolist()        # a scalar rank -> one row
    [1, 0, 0]
    """
    xnp = mask_numpy(ranks)
    return xnp.arange(pad) < xnp.asarray(ranks)[..., None]


def require_pads_cover(
        sizes: Annotated[
            Sequence[Tuple[str, int, Union[int, Sequence[int], NDArray]]], Spec(len='k')
        ],               # each (name, padded size, the sizes it pads); traced sizes have no values, and pass
        hint: str = '',              # appended to the message
        who:  Optional[str] = None,  # the caller, for the message
) -> None:
    """Raise ``ValueError`` if a padded size is below the largest size it pads.

    Converting a ragged object to the uniform layout pads its cores; a smaller size would cut them,
    and the uniform object would represent something else.

    >>> require_pads_cover([('n', 5, 5), ('r', 2, 3)])
    Traceback (most recent call last):
    ValueError: padded size r=2 is too small: this object needs r >= 3.
    """
    for name, padded, padded_sizes in sizes:
        if is_traced(padded_sizes):
            continue
        largest = int(np.max(np.asarray(padded_sizes), initial=0))
        if padded < largest:
            raise ValueError('%spadded size %s=%d is too small: this object needs %s >= %d.%s'
                             % (who + ': ' if who else '', name, padded, name, largest, hint))


def require_nonnegative(
        who:    str,                                                       # the caller, for the message
        sizes:  Sequence[Tuple[str, Union[int, Sequence[int], NDArray]]],  # each (argument name, its integers); traced ones have no values, and pass
) -> None:
    """Raise ``ValueError`` if a rank, or a cap on one, is negative.

    >>> require_nonnegative('f', [('tucker_ranks', (2, 3)), ('tt_ranks', (1, -2, 1))])
    Traceback (most recent call last):
    ValueError: f: tt_ranks = [1, -2, 1] has a negative entry; a rank is at least 0.
    """
    for name, integers in sizes:
        if not is_traced(integers) and np.any(np.asarray(integers) < 0):
            raise ValueError('%s: %s = %s has a negative entry; a rank is at least 0.' % (who, name, np.asarray(integers).tolist()))


def _supercore_real_slots(
        apply_masks:  Callable,           # ufv_apply_frame_masks, or one taking the supercores alone
        supercores:   Sequence[NDArray],  # the supercores (numpy, jax or tracers: only their shapes are read)
        statics:      Tuple = (),         # (shape, masks): what apply_masks takes after the supercores
) -> Tuple[NDArray, ...]:  # bool, one per supercore, its shape: True on the real slots
    """The elementwise masks of a uniform object's supercores: the mask chokepoint applied to host ones. On the host where the
    masks are, also under jit (the shapes are static), for ``mask=`` of the corewise comparisons and reductions.
    Coordinates, which carry no masks of their own, pass ``lambda c: ufv_apply_coordinates_masks(c, shape, masks)``
    and no ``statics``."""
    real = apply_masks(tuple(np.ones(np.shape(sc)) for sc in supercores), *statics)
    return tuple(r != 0 for r in real)


def _select_real_slots(
        apply_masks:  Callable,           # as _supercore_real_slots
        supercores:   Sequence[NDArray],  # the supercores (numpy, jax or tracers)
        statics:      Tuple = (),         # as _supercore_real_slots
) -> Tuple[NDArray, ...]:  # the supercores, masked (same dtypes)
    """The supercores masked against the host masks of :py:func:`_supercore_real_slots`; the real slots are returned
    bitwise unchanged."""
    xnp, _, _ = get_backend(True, tree_contains_jax(tuple(supercores)))
    real = _supercore_real_slots(apply_masks, supercores, statics)
    return tuple(xnp.where(m, sc, xnp.zeros((), dtype=sc.dtype)) for sc, m in zip(supercores, real))
