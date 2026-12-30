# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
'''Safe / unsafe mode: numerical **precondition** checks gated by an ambient safety tolerance.

The library distinguishes (see ``docs/contributor/numerical_contract_catalog.md``):

- **consistency / well-formedness** checks (shapes, ranks, a tangent's coordinates against its frame) -- always run, in both
  modes, at construction. These are *not* governed by this module.
- **preconditions** -- the operation is numerically wrong without them, but a violation is not
  *malformedness*. These run **only in safe mode**, and every one of them is **numerical**
  (same-frame, orthogonal frame, gauged coordinates, tied factors): compared at a tolerance that follows
  the precision of the numbers,
  and **eager-only** (a tracer cannot be branched on, so they skip under a jax trace).

**Minimal ranks are NOT among them** -- not in either flavour. Minimal rank was measured, op by op,
against a dense oracle and is a correctness precondition for *nothing*: the tangent machinery needs only
per-core orthonormality plus the gauge conditions, and an orthonormal frame carries excess rank harmlessly
as slack between its four rank stores (``down``/``up``, ``left``/``right``). Enforcing it would reject
legitimate frames -- including every frame :py:meth:`T3Frame.random_orthogonal` returns for an
over-ranked request. ``has_minimal_ranks`` (structural) and ``has_numerically_minimal_ranks`` remain as
**diagnostics**; see ``docs/numerical_contracts.md`` for the verdict and ``docs/frame_variations.md`` for
why excess rank is inert.

Safe vs unsafe is an ambient setting (a :py:class:`contextvars.ContextVar`): a
:py:class:`SafetyTolerances` pair is **safe mode**; ``None`` is **unsafe mode**. The default is **safe**.

**Two tolerances, for double and single precision.** An orthonormal frame computed in float64 is orthonormal to
~1e-15, one computed in float32 to ~1e-7, so one tolerance cannot serve both. A check uses ``rtol_single`` when any
floating-point array among its inputs has less than double precision, else ``rtol_double``. Whether the arrays are numpy
or jax does not matter; jax computes in float32 unless ``jax_enable_x64`` is set.

Numerical checks are **eager-only** -- skipped under a jax trace (you cannot branch on a tracer, and jit is
for performance, which is unsafe by definition). The contract: validate eagerly in safe mode, then jit
(effectively unsafe) for speed. This module is the **mechanism** only; the per-op checks are wired at the
call sites that own the relevant ``T3*`` objects (see the catalog).

Examples
--------
>>> import numpy as np
>>> import t3toolbox.safety as safety
>>> print(safety.current_safety())                          # default: safe (double, single)
SafetyTolerances(rtol_double=1e-09, rtol_single=1e-05)
>>> print(safety.effective_rtol((np.zeros(3),)))            # float64
1e-09
>>> print(safety.effective_rtol((np.zeros(3), np.zeros(2, np.float32))))   # some float32
1e-05
>>> with safety.unsafe():
...     print(safety.current_safety(), safety.checks_active(np.zeros(3)))
None False
>>> print(safety.current_safety() is None)                  # restored on exit
False

``frames_equal`` is the honest "same tangent space" test -- it accepts value-equal-but-different-object
frames (a jit round-trip), unlike object identity:

>>> a = (np.ones((2, 3)),)
>>> b = (np.ones((2, 3)),)                                   # value-equal, different objects
>>> print(a is b, safety.frames_equal(a, b))
False True
>>> print(safety.frames_equal(a, (np.zeros((2, 3)),)))       # genuinely different
False
'''

import contextlib
import contextvars
import typing as typ
from types import ModuleType

import numpy as np

import t3toolbox.backend.base.corewise as corewise
from t3toolbox.backend.base.common import NDArray, jax_available
from t3toolbox.backend.base.type_patterns import _STRUCTURAL, Property, is_asked_for, masks_of_argument, signature_statements

__all__ = [
    'SafetyTolerances',
    'DEFAULT_RTOL_DOUBLE',
    'DEFAULT_RTOL_SINGLE',
    'safe',
    'unsafe',
    'current_safety',
    'set_default_safety',
    'effective_rtol',
    'comparison_rtol',
    'is_tracing',
    'checks_active',
    'require',
    'cores_equal',
    'frames_equal',
    'frames_equal_or_skip',
    'check_numerical_properties',
]

DEFAULT_RTOL_DOUBLE = 1e-9       # float64
DEFAULT_RTOL_SINGLE = 1e-5       # float32 and below: far looser residuals


class SafetyTolerances(typ.NamedTuple):
    '''The two precondition-check tolerances; the one used follows the precision of the arrays checked.'''
    rtol_double: float
    rtol_single: float


_DEFAULT = SafetyTolerances(DEFAULT_RTOL_DOUBLE, DEFAULT_RTOL_SINGLE)
_safety = contextvars.ContextVar('t3_safety', default=_DEFAULT)   # a SafetyTolerances (safe) or None (unsafe)


def current_safety() -> typ.Optional[SafetyTolerances]:
    '''The ambient :py:class:`SafetyTolerances` (safe mode) or ``None`` (unsafe mode).'''
    return _safety.get()


def _tolerances(
        who:          str,                  # the calling function, for the message
        rtol_double:  typ.Optional[float],  # both positive, or both None
        rtol_single:  typ.Optional[float],
) -> typ.Optional[SafetyTolerances]:  # None (unsafe mode) when both are None
    if rtol_double is None and rtol_single is None:
        return None                             # the ContextVar's own None-means-unsafe convention
    for name, v in (('rtol_double', rtol_double), ('rtol_single', rtol_single)):
        if v is None or not (float(v) > 0):
            raise ValueError('%s: %s must be a positive number, or BOTH tolerances None for '
                             'unsafe mode; got rtol_double=%r, rtol_single=%r' % (who, name, rtol_double, rtol_single))
    return SafetyTolerances(rtol_double, rtol_single)


def set_default_safety(
        rtol_double:  typ.Optional[float] = DEFAULT_RTOL_DOUBLE,  # both positive, or both None: unsafe mode
        rtol_single:  typ.Optional[float] = DEFAULT_RTOL_SINGLE,
) -> None:
    '''Set the safety tolerances for the current context. Prefer the :py:func:`safe` / :py:func:`unsafe`
    context managers for scoped changes; use this for a script-level default.

    ``set_default_safety(None, None)`` makes **unsafe** the default (the only script-level way to do so;
    ``unsafe()`` is a context manager). Otherwise both tolerances must be positive numbers -- a lone
    ``None`` is rejected here rather than failing inside the first precondition check.

    Scope: a ``contextvars`` variable, so the setting applies to the **current context** -- the calling
    thread, or the current asyncio task and the tasks it spawns afterwards. Threads started before or
    independently see the module default (safe); set it in each thread, or use the context managers.'''
    _safety.set(_tolerances('set_default_safety', rtol_double, rtol_single))


@contextlib.contextmanager
def safe(
        rtol_double:  typ.Optional[float] = DEFAULT_RTOL_DOUBLE,  # both positive, or both None: unsafe mode
        rtol_single:  typ.Optional[float] = DEFAULT_RTOL_SINGLE,
) -> typ.Iterator[None]:
    '''Context manager: run numerical precondition checks within the block, at these tolerances (two positive numbers;
    both ``None`` is unsafe mode, as in :py:func:`set_default_safety`).'''
    token = _safety.set(_tolerances('safe', rtol_double, rtol_single))
    try:
        yield
    finally:
        _safety.reset(token)


@contextlib.contextmanager
def unsafe() -> typ.Iterator[None]:
    '''Context manager: skip numerical precondition checks within the block (performance / jit).'''
    token = _safety.set(None)
    try:
        yield
    finally:
        _safety.reset(token)


def _is_single(
        data: typ.Any,  # arrays, or nested tuples and lists of them; what is not a floating-point array is passed over
) -> bool:  # some floating-point array has less than double precision
    if isinstance(data, (list, tuple)):
        return any(_is_single(x) for x in data)
    dtype = getattr(data, 'dtype', None)
    return dtype is not None and np.issubdtype(dtype, np.floating) and dtype.itemsize < 8


def effective_rtol(
        *inputs: typ.Any,  # arrays, or nested tuples and lists of them
) -> typ.Optional[float]:  # None: unsafe mode
    '''The tolerance to use for a check on these inputs (``rtol_single`` if any floating-point array
    among them has less than double precision, else ``rtol_double``), or ``None`` in unsafe mode. Pass the operand
    data trees, e.g. ``effective_rtol(frame.data)``.'''
    tols = _safety.get()
    if tols is None:
        return None
    return tols.rtol_single if _is_single(inputs) else tols.rtol_double


def comparison_rtol(
        *inputs: typ.Any,  # arrays, or nested tuples and lists of them
) -> float:
    '''The default tolerance for the named equality checks (``allclose`` and friends): the
    ambient tolerance for their precision, falling back to the defaults in unsafe mode. A pure comparison is
    mode-agnostic (like :py:func:`frames_equal`), so unlike :py:func:`effective_rtol` this never
    returns ``None``.'''
    tols = _safety.get() or _DEFAULT
    return tols.rtol_single if _is_single(inputs) else tols.rtol_double


_trace_probe = None  # a committed jax array; lazily built (fallback trace detector, see _inside_jax_trace)


def _inside_jax_trace() -> bool:
    '''True iff we are inside a **jit** trace, independent of the inputs (the committed-array probe).

    Needed because a numerical check can operate on **closed-over concrete** arrays (not tracers): inside
    a jit trace, even a jnp op on a committed array yields a (constant) tracer, so ``bool(...)`` on the
    result would fail. Inspecting only the passed arrays (``is_tracing``'s fast path) misses this. The
    probe: an op on a committed array is a tracer iff we are jit-tracing.

    Deliberately jit-only: under ``grad``/``vmap`` with concrete operands the probe returns
    False and the checks simply run -- harmless, since concrete operands mean ``bool(...)`` works, and the
    checks pass or fail on their merits. (The old primary detector, ``jax.core.trace_state_clean``, does
    not exist in jax 0.10; it cost a raise/catch per check and promised any-transform detection the
    fallback never delivered.)'''
    if not jax_available:
        return False
    import jax
    global _trace_probe
    try:
        if _trace_probe is None:
            with jax.ensure_compile_time_eval():   # a concrete array even when first made inside a trace
                _trace_probe = jax.numpy.zeros(1)
        return isinstance(_trace_probe + _trace_probe, jax.core.Tracer)
    except Exception:
        return False


def is_tracing(
        *arrays: typ.Any,  # arrays; a nested tuple of them is not looked into
) -> bool:
    '''True if we are inside a jax transform: any argument is a tracer (catches jit / grad / vmap
    operands), **or** we are inside a jit trace with only closed-over concrete operands (the probe --
    see :py:func:`_inside_jax_trace`).'''
    if not jax_available:
        return False
    import jax
    if any(isinstance(a, jax.core.Tracer) for a in arrays):
        return True
    return _inside_jax_trace()


def checks_active(
        *inputs: typ.Any,  # arrays, or nested tuples and lists of them
) -> bool:
    '''True iff numerical precondition checks should run here: **safe mode AND not under a jax trace.**

    Pass the operand arrays/trees so tracing is detected; a check site computes its (possibly expensive)
    numerical condition only when this returns True::

        if safety.checks_active(frame.data):
            safety.require(frame.is_orthogonal(atol=safety.effective_rtol(frame.data)).all(), 'frame not orthogonal')
    '''
    return _safety.get() is not None and not is_tracing(*_flatten_arrays(inputs))


def require(
        condition:  typ.Union[bool, NDArray],  # one truth value, not one for each stack element
        message:    str,
) -> None:
    '''Raise ``ValueError(message)`` if ``condition`` is falsy. Call only inside a :py:func:`checks_active`
    guard, so the (possibly expensive) condition is not computed in unsafe mode / under a trace.'''
    if not condition:
        raise ValueError(message)


def _real_content(
        frame: typ.Any,  # a frame of either layer, or raw arrays
) -> typ.Any:  # the arrays; a frame is known by its attributes, since this module imports no class
    if hasattr(frame, 'apply_masks'):
        return frame.apply_masks().data[:4]
    return frame if isinstance(frame, (tuple, list)) or not hasattr(frame, 'up_tt_cores') else frame.data


def cores_equal(
        cores1:     typ.Any,                     # arrays, or nested tuples and lists of them: stack axes, then the axes of a core
        cores2:     typ.Any,                     # the same
        core_ndim:  int,                         # the number of axes of one core: 2 for (n, N), 3 for (r, n, r)
        rtol:       typ.Optional[float] = None,  # relative to the larger of the two norms; None: the ambient tolerance
) -> bool:
    '''Numerical equality of two sequences of cores: the same shapes and, for every core ``A``, ``B`` of every stack element,
    ``||A - B|| <= rtol * max(||A||, ||B||)`` in the Frobenius norm.

    The axes in front of a core are a stack: ``C``, or the mode axis and ``C`` of a supercore, whose padding the caller masks first.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.safety as safety
    >>> A, B = np.eye(3), np.eye(3)
    >>> B[0, 1] = 1e-16                                          # rounding, in a core of norm sqrt(3)
    >>> print(safety.cores_equal((A,), (B,), 2))
    True
    >>> print(safety.cores_equal((1e6 * A, A), (1e6 * A, 1.0001 * A), 2))   # each core by itself
    False
    '''
    if rtol is None:
        rtol = comparison_rtol(cores1, cores2)
    flat1, flat2 = ([np.asarray(core) for core in _flatten_arrays(cores)] for cores in (cores1, cores2))

    def norms(A):  # one for each stack element
        return corewise.corewise_stack_norm(A, A.ndim - core_ndim)
    return len(flat1) == len(flat2) and all(
        A.shape == B.shape and bool(np.all(norms(A - B) <= rtol * np.maximum(norms(A), norms(B)))) for A, B in zip(flat1, flat2))


def frames_equal(
        data1:  typ.Any,                     # a frame of either layer, or a nested tuple of arrays, the real content only
        data2:  typ.Any,                     # the same
        rtol:   typ.Optional[float] = None,  # core by core, relative to the core's norm; None: the ambient tolerance
) -> bool:
    '''Numerical equality of two frames, given as frames or as nested core tuples (e.g. ``T3Frame.data``).

    The honest "same tangent space" test: two frames are the same iff their cores are equal, each core of each stack
    element up to rounding (:py:func:`cores_equal`). It accepts
    the value-equal-but-different-object frames a jit round-trip produces, while rejecting a genuinely
    different frame. Raw arrays are the **real content only**: a padded representation (the
    uniform layer) masks its supercores first (``ufv_apply_frame_masks``), so don't-care padding never
    participates; a ``UT3Frame`` is masked here.
    ``rtol`` defaults to the ambient tolerance for their precision (falling back to the defaults if
    unsafe -- this is a pure comparison, mode-agnostic).

    Per core, because the tensor of a tangent is linear in each core: to first order, the errors of the cores add up in it.'''
    (down1, *tt1), (down2, *tt2) = _real_content(data1), _real_content(data2)
    if rtol is None:
        rtol = comparison_rtol(down1, tt1, down2, tt2)
    return cores_equal(down1, down2, 2, rtol) and cores_equal(tt1, tt2, 3, rtol)


def frames_equal_or_skip(
        data1:  typ.Any,  # as in frames_equal
        data2:  typ.Any,
) -> bool:
    '''The convenience guard for "same frame": ``True`` when checks are inactive (unsafe / under a trace)
    or when the frames are numerically equal (at the tolerance for their precision) -- so a call site reads::

        if not (b1 is b2 or safety.frames_equal_or_skip(b1.data, b2.data)):
            raise ValueError('tangents are in different tangent spaces')

    The ``b1 is b2`` identity is the O(1) fast path; this only runs (and only matters) when the objects
    differ but may still represent the same frame (the jit round-trip).'''
    return not checks_active(data1, data2) or frames_equal(data1, data2)


def check_numerical_properties(
        function:  typ.Callable,                     # the calling function, whose signature states the properties
        values:    typ.Mapping[str, typ.Any],        # its arguments: locals(), before any is reassigned

        sharing: typ.Optional[typ.Sequence] = None,  # the group label of each mode, for "tied"; None: that of an argument of this name
        who:     typ.Optional[str] = None,           # the name a refusal starts with, where the function speaks for its caller; None: its own
) -> None:
    '''Check what a signature states of the numbers in its arguments, ``Spec(frame='F', properties='orthonormal frame')``, or
    raise a ``ValueError`` that names the function, the argument and the way out. In safe mode, and not under a jax trace.
    The second line of a function, after ``match_types(f, locals())``, which decides in every mode whatever shapes and masks
    say: that two frames have one structure, ``minimal ranks``, ``prefix masks``.

    - ``frame='F'``: the arguments with one letter are at one frame: its cores are equal in each.
    - ``properties=``: ``orthonormal frame``, ``tied``, and ``orthogonal(tt[0])``, ``orthogonal(tt[d-1])``: a T3 in right- or
      left-orthogonal form. A property whose condition does not hold is not asked for:
      ``if entrywise`` reads the argument of that name, ``if sharing`` the argument of this function.

    A property is about the real slots. An object that does not hold its masks (a :py:class:`~t3toolbox.uniform.UT3Supercores`, a frame's or a tangent's) has
    them in another argument, the one whose ``value=`` is the mask that ``real=`` names; ``None`` there says that every slot is real.

    **Not checked here**: that a :py:class:`~t3toolbox.tangent_vectors.T3Tangent` is tied, which needs the base point's
    companion, so the function that has it checks; ``point=``; and what is stated of the return.

    Examples
    --------
    >>> import typing as typ
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.safety as safety
    >>> from t3toolbox.backend.base.type_patterns import Spec, match_types
    >>> def cosine(
    ...         u: typ.Annotated[t3t.T3Tangent, Spec(frame='F', properties='orthonormal frame')],
    ...         v: typ.Annotated[t3t.T3Tangent, Spec(frame='F')],
    ... ):
    ...     match_types(cosine, locals())
    ...     safety.check_numerical_properties(cosine, locals())
    ...     u, v = u.gauged(), v.gauged()
    ...     return u.coordinate_dot(v) / (u.coordinate_norm() * v.coordinate_norm())
    >>> np.random.seed(0)
    >>> x, y = (t3t.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> f, g = (t3t.MANIFOLD.base_point(z).frame for z in (x, y))
    >>> u = t3t.MANIFOLD.randn(f)
    >>> print(round(float(cosine(u, 2.0 * u)), 6))
    1.0
    >>> cosine(u, t3t.MANIFOLD.randn(g))                 # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: cosine, the arguments u and v: the two are at different frames. ...
    '''
    who, at = who or function.__qualname__, {}              # at: letter -> (argument, frame)
    sharing = values.get('sharing') if sharing is None else sharing
    for name, found in signature_statements(function).items():
        value = values.get(name)
        stated = next((s for classes, s in found if isinstance(value, classes)), None)
        if stated is None:                           # the return, None, or a class of which nothing is said
            continue
        frame = getattr(value, 'frame', value)
        masks = _separate_masks(function, values, name)    # (masks,), or () for an object that holds what it needs
        if stated.frame is not None:
            first, other, *other_masks = at.setdefault(stated.frame, (name, frame, *masks))
            if first != name and (other is not frame or masks):
                _frames(frame)._require_equal_frames(other, *other_masks, frame, *masks, who if 'self' in (first, name) else
                                                    '%s, the arguments %s and %s' % (who, first, name))
        for p in stated.properties + stated.limitations:
            if p.word in _STRUCTURAL or p.group is not None or not is_asked_for(p, {'sharing': sharing, **values}, who, name):
                continue
            if p.word == 'orthonormal frame':
                _frames(frame)._require_orthogonal_frame(frame, *masks, who)
            elif p.word in ('orthogonal(tt[0])', 'orthogonal(tt[d-1])'):
                _require_canonical(value, p, who, 'the T3 itself' if name == 'self' else name, *masks)
            elif p.word == 'tied':
                _require_tied(value, sharing, who, 'the T3 itself' if name == 'self' else name, *masks)
            else:
                raise SyntaxError('%s, the annotation of %s: %r has no check, so an argument cannot ask for it'
                                  % (who, name, p.word))


def _frames(frame: typ.Any) -> ModuleType:  # the module of a frame's layer (they import this one)
    import t3toolbox.tangent_vectors as ragged
    import t3toolbox.uniform_tangent_vectors as uniform
    import t3toolbox.uniform.tangent_vectors as separate
    return separate if isinstance(frame, separate.UT3FrameSupercores) else uniform if isinstance(frame, uniform.UT3Frame) else ragged


def _separate_masks(function: typ.Callable, values: typ.Mapping[str, typ.Any], name: str) -> typ.Tuple:
    '''The masks of the argument ``name`` where it does not hold them, a T3's two or a frame's four, as one entry; ``()`` for another object.'''
    import t3toolbox.uniform.corewise_vectors as separate_vectors
    import t3toolbox.uniform.tangent_vectors as separate_frames
    import t3toolbox.uniform.tucker_tensor_train as separate_t3
    value = values[name]
    if isinstance(value, separate_t3.UT3Supercores):
        found = masks_of_argument(function, values, name)
        return (separate_t3._given(value, None).data if found is None else (found['tucker_supercore'][0], found['tt_supercore'][0]),)
    if isinstance(value, separate_vectors._CorewiseCoordinates):
        found = masks_of_argument(function, values, name)
        dB, dG = value.coordinates
        return ((np.ones((value.d, dB.shape[-2]), dtype=bool), np.ones((value.d + 1, dG.shape[-1]), dtype=bool)) if found is None else
                (found['coordinates.dB'][0], found['coordinates.dG'][0]),)
    frame, path = (value.frame, 'frame.') if hasattr(value, 'frame') else (value, '')
    if isinstance(frame, separate_frames.UT3FrameSupercores):
        found = masks_of_argument(function, values, name)
        return (separate_frames._given(frame, None).data if found is None else tuple(found[path + array][axis] for array, axis in (
            ('down_tucker_supercore', 0), ('up_tt_supercore', 1), ('left_tt_supercore', 0), ('right_tt_supercore', 0))),)
    return ()


def _require_canonical(x: typ.Any, p: Property, who: str, argument: str, *masks: typ.Any) -> None:
    '''Safe mode: the T3 ``x``, with its ``masks`` if it does not hold them, is in right- (``orthogonal(tt[0])``) or left-orthogonal form
    (``orthogonal(tt[d-1])``).'''
    import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
    arrays = x.supercores if masks else x.data[:2]
    if checks_active(arrays):
        side = 'right' if p.word == 'orthogonal(tt[0])' else 'left'
        good = (ut3_orthogonalization.ut3_orthogonality_residual(arrays, x.shape, *masks, side) <= effective_rtol(arrays) if masks else
                getattr(x, 'is_%s_orthogonal' % side)(effective_rtol(arrays))).all()
        require(good, '%s%s requires %s in %s-orthogonal form (is_%s_orthogonal()), and it is not. %sun in unsafe mode '
                      '(safety.unsafe()).' % (who, '' if p.condition is None else '(%s=True)' % p.condition, argument, side, side,
                                              'R' if p.condition is None else 'Leave out %s, or r' % p.condition))


def _require_tied(x: typ.Any, sharing: typ.Sequence, who: str, argument: str, *masks: typ.Any) -> None:
    '''Safe mode: the Tucker cores of ``x`` (a T3, a frame, a base point's frame, a corewise vector) are equal within each group. ``masks``: of a T3 or a
    frame that does not hold them.'''
    import t3toolbox.backend.algebra.sharing as backend_sharing
    import t3toolbox.backend.algebra.ufv_masking as ufv_masking
    frame = x.frame if hasattr(x, 'centers') else x if hasattr(x, 'up_tt_cores') or hasattr(x, 'up_tt_supercore') else None
    if masks and frame is not None:                  # a frame, or a base point: its Tucker factors are the down cores
        data = (frame.supercores[0], frame.supercores[2], x.shape, (masks[0][0], masks[0][2]))
    elif masks and hasattr(x, 'supercores'):
        data = (*x.supercores, x.shape, *masks)
    elif masks and not hasattr(x, 'frame'):          # a vector of the core space, its stack K in front of that of the masks
        data = (*x.coordinates, x.shape, ufv_masking._masks_over_stack(masks[0], masks[0][0].shape[1:-1], x.stack_shape))
    elif frame is not None:
        data = frame.data
        data = (data[0], data[2]) + (() if len(data) == 4 else (data[4], (data[5][0], data[5][2])))
    elif hasattr(x, 'frame'):                        # a tangent: see check_numerical_properties
        return
    else:                                            # a T3, or a corewise vector
        data = x.coordinates + ((x.shape, x._full_masks) if hasattr(x, 'masks') else ()) if hasattr(x, 'coordinates') else x.data
    if checks_active(data[:2]):
        residual = (backend_sharing.tucker_sharing_residual(data[0], sharing) if len(data) == 2 else
                    backend_sharing.ut3_sharing_residual(data[:2], data[2], data[3], sharing))
        require(bool((residual <= effective_rtol(data[0] if len(data) == 2 else data[:2])).all()),
                '%s requires %s tied within each sharing group. Make a tied point with the geometry\'s base_point (or '
                'backend.algebra.sharing.tucker_tie_factors) and a tied vector with its randn or riesz, or run in unsafe mode (safety.unsafe()).' % (who, argument))


def _flatten_arrays(tree: typ.Any) -> typ.List[typ.Any]:  # the leaves of nested tuples and lists
    out = []
    if isinstance(tree, (tuple, list)):
        for sub in tree:
            out.extend(_flatten_arrays(sub))
    else:
        out.append(tree)
    return out
