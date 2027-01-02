# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Every public function of ``t3toolbox.uniform`` can be traced by jax: it can be part of a compiled program, and no ``np.`` stands in it where the module
that follows from the arrays, ``xnp``, should.

Tracing calls a function once with *tracers* in place of arrays, which have a shape and no values. A numpy function that needs the values raises, and so does
an ``if`` on a number, or a shape that depends on data. Nothing is compiled, nothing is run on jax, and no number is looked at: numbers are tested in numpy,
in the other files of this folder.

**A row** of ``CALLS`` is ``name: (inputs, function)``: the function is called with these inputs of :py:func:`problem`, in this order, each of them traced.
A call that takes masks is traced twice:

- with the masks traced too. The program then depends on nothing but shapes, so one program serves every pattern of ranks at those widths;
- with the masks closed over: numpy arrays, constants of the program, as they are in most programs.

``NEEDS_THE_MASKS`` are the calls that read the values of the masks. They refuse traced masks, and are traced the second way only. ``NO_ROW`` says what is not
traced, and why. ``test_every_public_name_is_here`` fails for a new function until it is in one of the three.

A row takes one path through its function. An option that changes the path has a row of its own, named ``'function, option'``.
"""
import inspect
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from t3toolbox.backend.base import common

SHAPE, SHARING = (4, 4, 5), (0, 0, 1)
C, K, W = (2,), (3,), (4,)                                    # the stacks of points, of vectors at each, and of samples
MAN, CORE = ut3.MANIFOLD, ut3.COREWISE
SHARED_MAN, SHARED_CORE = ut3.shared(MAN, SHARING), ut3.shared(CORE, SHARING)


def problem():
    """The inputs, by name: numpy arrays, with stacks, boundary legs wider than one, gaps between the real slots, and tied Tucker factors."""
    rng = np.random.default_rng(0)
    np.random.seed(0)                                         # for what the library draws
    normal, r = rng.standard_normal, 5
    x, m = ref.tied(*ref.random_t3(rng, SHAPE, C, n=4, r=r, tucker_ranks=(3, 3, 2), tt_ranks=(2, 3, 4, 3), junk=1.0), SHARING)    # the ranks are minimal
    y, my = ref.random_t3(rng, SHAPE, C, n=3, r=6, legs=(m.tt_edge_mask[0], m.tt_edge_mask[-1]), junk=1.0)
    p, fm = SHARED_MAN.base_point(x, m)
    v, dx = SHARED_MAN.randn(p, fm, K), SHARED_CORE.randn(x, m, K)
    xs, ms = ut3.squash_tails(x, m)
    pa, ma = ut3.augmented_base_point(xs, ms, (4, 4, 3), (1, 4, 4, 1), (7, 7, 8, 8))
    t = t3t.TuckerTensorTrain.stack(ut3.to_t3(x, m))
    tp = t3t.MANIFOLD.base_point(t)
    tv, tdx = t3t.MANIFOLD.randn(tp.frame, K), t3t.COREWISE.randn(t, K)

    def message(F=()):                                        # what a neighbouring piece sends, all four parts
        return ut3.BoundaryMessage(*(normal(F + W + k + C + (r,)) for k in ((), K, (), K)))
    return dict(
        x=x, m=m, y=y, my=my,                                                                    # two T3s, of different widths
        x_left=ref.orthogonal_t3(x, m, 2), x_right=ref.orthogonal_t3(x, m, 0),                   # left-orthogonal, and right-orthogonal
        p=p, frame=p.frame, fm=fm, data=SHARED_MAN.shared_frame_data(p, fm),                     # a point
        v=v, v0=v.unstack_tangents()[0], g=ut3.UT3CotangentSupercores(p.frame, v.coordinates),   # vectors and covectors at it
        dx=dx, gx=ut3.UT3CorewiseCotangentSupercores(dx.coordinates, SHAPE),                     # the same in the space of cores
        x1=x.unstack()[0], m1=m.unstack()[0], v1=v.unstack()[0], fm1=fm.unstack()[0],            # one element of the stack
        xs=xs, ms=ms, pa=pa, ma=ma,                                         # legs of size 1, for the augmented frames
        t=t, tp=tp, tv=tv, tg=t3t.T3Cotangent(tp.frame, tv.coordinates), tdx=tdx, tgx=t3t.T3CorewiseCotangent(tdx.coordinates),       # ragged
        index=np.stack([rng.integers(N, size=W) for N in SHAPE]), ww=ref.random_vectors(rng, SHAPE, x.N, W),             # samples
        jets=ref.random_vectors(rng, SHAPE, x.N, (2,) + W), ww_list=[normal(W + (N,)) for N in SHAPE],
        a=normal(r), b=normal(C + (r,)), w=normal(W + C + (r,)), M=normal((r, 6)), MC=normal(C + (r, 6)),                # what closes a leg
        left=message(), right=message(), jets_left=message((3,)), jets_right=message((3,)),
        s=normal(C), sk=normal(K + C), scales=ref.random_vectors(rng, SHAPE, x.N))


MASKS = {'m', 'my', 'fm', 'm1', 'fm1', 'ms', 'ma'}            # the inputs that are masks


def named(prefix, inputs, names, obj=ut3):
    """The rows of functions that take the same inputs."""
    return {prefix + name: (inputs, getattr(obj, name)) for name in names.split()}


# ----------------------------------------------------------------------------------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------------------------------------------------------------------------------
CALLS = {
    # a T3
    **named('', 'x m', 'apply_masks to_dense norm sum squash_tails compact down_orthogonalize_tucker_cores up_orthogonalize_tt_cores left_orthogonalize_tt_cores '
                       'right_orthogonalize_tt_cores is_left_orthogonal is_right_orthogonal t3svd rank_adjustment_sweep orthogonal_representations '
                       't3svd_orthogonal_representations minimal_ranks has_minimal_ranks'),
    'to_dense, closing vectors': ('x m a b', ut3.to_dense),
    'norm, every slot real': ('x', lambda x: ut3.norm(x, None)),
    'norm, a closing vector and an open leg': ('x m a', lambda x, m, a: ut3.norm(x, m, a, 'open')),
    'norm, not orthogonalized': ('x m a', lambda x, m, a: ut3.norm(x, m, 'open', a, use_orthogonalization=False)),
    'squash_tails, a closing vector and an open leg': ('x m b', lambda x, m, b: ut3.squash_tails(x, m, b, 'open')),
    'inner': ('x y m my', ut3.inner),
    'inner, a matrix and an open leg': ('x y m my M', lambda x, y, m, my, M: ut3.inner(x, y, m, my, M, 'open')),
    'inner, not orthogonalized': ('x y m my MC', lambda x, y, m, my, M: ut3.inner(x, y, m, my, 'open', M, use_orthogonalization=False)),
    'allclose': ('x y m my', ut3.allclose),
    'allclose, open legs': ('x y m my', lambda x, y, m, my: ut3.allclose(x, y, m, my, left_boundary='open', right_boundary='open')),
    't3svd, capped': ('x m', lambda x, m: ut3.t3svd(x, m, max_tucker_ranks=(2, 2, 2), max_tt_ranks=(2, 2, 2, 2))),
    't3svd, shared': ('x m', lambda x, m: ut3.t3svd(x, m, max_tucker_ranks=(2, 2, 2), sharing=SHARING)),
    't3svd, already orthogonal': ('x_right m', lambda x, m: ut3.t3svd(x, m, assume_orthogonal=True)),
    'rank_adjustment_sweep, shared': ('x m', lambda x, m: ut3.rank_adjustment_sweep(x, m, sharing=SHARING)),
    'rank_adjustment_sweep, left to right': ('x m', lambda x, m: ut3.rank_adjustment_sweep(x, m, 'left_to_right')),
    'orthogonal_representations, already orthogonal': ('x_left m', lambda x, m: ut3.orthogonal_representations(x, m, already_left_orthogonal=True)),
    'has_shared_tucker_factors': ('x m', lambda x, m: ut3.has_shared_tucker_factors(x, m, SHARING)),
    'minimal_ranks, shared': ('x m', lambda x, m: ut3.minimal_ranks(x, m, SHARING)),
    'has_minimal_ranks, shared': ('x m', lambda x, m: ut3.has_minimal_ranks(x, m, SHARING)),
    'oversampled_ranks': ('x m', lambda x, m: ut3.oversampled_ranks(x, m, 1)),
    'oversampled_ranks, shared': ('x m', lambda x, m: ut3.oversampled_ranks(x, m, 1, SHARING)),
    'map_over_stack': ('x m', lambda x, m: ut3.map_over_stack(ut3.norm, x, m)),

    # frames, points, vectors and covectors
    **named('', 'frame fm', 'frame_apply_masks frame_orthogonality_residual frame_is_orthogonal frame_orthonormal_ranks frame_has_orthonormal_ranks '
                            'frame_minimal_ranks frame_has_minimal_ranks frame_squash_tails frame_orthonormalized random_orthogonal_frame_like'),
    **named('', 'p fm', 'base_point_to_ut3 base_point_consistency_residual base_point_is_consistent base_point_squash_tails base_point_orthonormalized'),
    **named('', 'v fm', 'tangent_apply_masks tangent_squash_tails tangent_to_ut3 tangent_to_ut3_fixed_environment tangent_to_dense gauged gauge_residual '
                        'is_gauged tangent_coordinate_norm normalized tangent_orthonormalized'),
    **named('', 'v v fm', 'tangent_add tangent_coordinate_dot tangent_allclose'),
    **named('', 'g v fm', 'tangent_pair cotangent_coordinate_dot'),
    **named('', 'g g fm', 'cotangent_add cotangent_allclose'),
    **named('', 'frame y fm my', 'ambient_to_cotangent'),
    'frame_is_orthogonal, every slot real': ('frame', lambda frame: ut3.frame_is_orthogonal(frame, None)),
    'frame_minimal_ranks, shared': ('frame fm', lambda frame, fm: ut3.frame_minimal_ranks(frame, fm, SHARING)),
    'frame_has_minimal_ranks, shared': ('frame fm', lambda frame, fm: ut3.frame_has_minimal_ranks(frame, fm, SHARING)),
    'frame_allclose': ('frame frame fm', ut3.frame_allclose),
    'frame_squash_tails, a closing vector and an open leg': ('frame fm a', lambda frame, fm, a: ut3.frame_squash_tails(frame, fm, a, 'open')),
    'base_point_squash_tails, a closing vector and an open leg': ('p fm b', lambda p, fm, b: ut3.base_point_squash_tails(p, fm, 'open', b)),
    'base_point_allclose': ('p p fm', ut3.base_point_allclose),
    'base_point_at_augmented_frame': ('p frame fm fm', ut3.base_point_at_augmented_frame),
    'tangent_squash_tails, a closing vector and an open leg': ('v fm a', lambda v, fm, a: ut3.tangent_squash_tails(v, fm, a, 'open')),
    'tangent_to_dense, closing vectors': ('v fm a b', ut3.tangent_to_dense),
    'tangent_to_ut3_boundaries': ('v', ut3.tangent_to_ut3_boundaries),
    'tangent_to_ut3_boundaries, a closing vector and an open leg': ('v b', lambda v, b: ut3.tangent_to_ut3_boundaries(v, b, 'open')),
    'stack_tangents': ('v v fm', lambda u, v, fm: ut3.stack_tangents((u, v), fm)),

    # the space of cores
    **named('', 'dx m', 'corewise_apply_masks coordinate_norm'),
    **named('', 'dx dx m', 'coordinate_dot corewise_allclose'),
    'pair': ('gx dx m', ut3.pair),
    **named('', 'x dx m', 'pushforward pushforward_fixed_environment'),
    'pushforward_boundaries': ('x dx', ut3.pushforward_boundaries),
    'pushforward_boundaries, a closing vector and an open leg': ('x dx a', lambda x, dx, a: ut3.pushforward_boundaries(x, dx, a, 'open')),

    # from the ragged layer
    'from_t3': ('t', lambda t: ut3.from_t3(t, N=6, n=4, r=5)),
    'from_t3frame': ('tp', lambda p: ut3.from_t3frame(p.frame, N=6, nD=4, nU=5, rL=6, rR=7)),
    'from_t3basepoint': ('tp', ut3.from_t3basepoint),
    'from_t3tangent': ('tv', ut3.from_t3tangent),
    'from_t3cotangent': ('tg', ut3.from_t3cotangent),
}

CONSTRUCTORS = {                                              # without an array among the inputs: called with use_jax=
    'zeros': lambda **use_jax: ut3.zeros(SHAPE, (2, 3, 2), (1, 2, 2, 1), C, **use_jax),
    'ones': lambda **use_jax: ut3.ones(SHAPE, C, **use_jax),
    'randn': lambda **use_jax: ut3.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), C, **use_jax),
    'random_orthogonal_frame': lambda **use_jax: ut3.random_orthogonal_frame(SHAPE, (2, 3, 2), (1, 2, 2, 1), C, **use_jax),
}


# ----------------------------------------------------------------------------------------------------------------------------------------------------
# Sampling. A transpose is traced at c = J v and a Hessian at c = the values, which have the shape that the legs and the jets ask for
# ----------------------------------------------------------------------------------------------------------------------------------------------------
def sampling(kind, w, ends='', legs=lambda *ends: {}, legs_of_transpose=None, option='', summed=True, **order):
    """The rows of the six functions of one kind. ``w``: the sample; ``ends``: the inputs from which ``legs`` makes ``incoming_left`` and ``incoming_right``."""
    f, Jx, Jx_t, H, J, J_t = (getattr(ut3, name % kind) for name in (
        '%s', '%s_corewise_tangent', '%s_corewise_transpose', '%s_corewise_hessian', 'tangent_%s', 'tangent_%s_transpose'))

    legs_t = legs_of_transpose or legs

    def row(z, masks, call, legs=legs):
        n = len(z.split()) + 2
        return ' '.join((z, w, masks, ends)), lambda *given: call(*given[:n], **legs(*given[n:]), **order)
    return {name % kind + option: a_row for name, a_row in {
        '%s': row('x', 'm', f),
        '%s_corewise_tangent': row('x dx', 'm', lambda x, dx, w, m, **o: Jx(x, w, dx, m, **o)),
        '%s_corewise_transpose': row('x dx', 'm', lambda x, dx, w, m, **o: Jx_t(x, w, Jx(x, w, dx, m, **o), m, sum_over_samples=summed, **o), legs_t),
        '%s_corewise_hessian': row('x dx', 'm', lambda x, dx, w, m, **o: H(x, w, f(x, w, m, **o), dx, m, sum_over_samples=summed, **o)),
        'tangent_%s': row('v', 'fm', J),
        'tangent_%s_transpose': row('v', 'fm', lambda v, w, fm, **o: J_t(v.frame, w, J(v, w, fm, **o), fm, sum_over_samples=summed, **o), legs_t),
    }.items()}


def both(left, right):
    return dict(incoming_left=left, incoming_right=right)


def both_of_transpose(left, right):                           # a transpose reads two parts, and its tilde part has the stack of its c
    return both(*(ut3.BoundaryMessage(z.plain, tilde=z.tilde_dot) for z in (left, right)))


for kind, w in (('entries', 'index'), ('apply', 'ww'), ('probe', 'ww')):
    CALLS.update(sampling(kind, w))
    CALLS.update(sampling(kind, w, 'w', lambda b: both('open', b), option=', an open leg and closing vectors', summed=False))
CALLS.update(sampling('entries', 'index', 'left right', both, both_of_transpose, ', messages'))
for kind in ('apply', 'probe'):
    CALLS.update(sampling(kind, 'jets', 'jets_left jets_right', both, both_of_transpose, ', jets and messages', order=(2,)))


# ----------------------------------------------------------------------------------------------------------------------------------------------------
# Members of the classes and of the geometries
# ----------------------------------------------------------------------------------------------------------------------------------------------------
CLASSES = {'UT3Supercores': 'x', 'UT3Masks': 'm', 'UT3FrameSupercores': 'frame', 'UT3FrameMasks': 'fm', 'UT3BasePointSupercores': 'p', 'UT3TangentSupercores': 'v',
           'UT3CotangentSupercores': 'g', 'UT3CorewiseTangentSupercores': 'dx', 'UT3CorewiseCotangentSupercores': 'gx'}      # and the input that is one

for cls, z in CLASSES.items():
    CALLS.update({'%s.%s' % (cls, name): (z, call) for name, call in {
        'unstack': lambda z: z.unstack(),
        'stack': lambda z: type(z).stack(z.unstack()),
    }.items()})
    if cls in ('UT3Supercores', 'UT3Masks', 'UT3FrameSupercores', 'UT3FrameMasks', 'UT3BasePointSupercores', 'UT3TangentSupercores', 'UT3CotangentSupercores'):
        widths = dict(n=6, r=7) if z in ('x', 'm') else dict(nD=6, nU=6, rL=7, rR=8)
        CALLS.update({'%s.%s' % (cls, name): (z, call) for name, call in {
            'reverse': lambda z: z.reverse(),
            'segment': lambda z: z.segment(1, 3),
            'concatenate': lambda z: type(z).concatenate([z.segment(0, 1), z.segment(1)]),
            'widened': lambda z, widths=widths: z.widened(**widths),
        }.items()})
    if not cls.endswith('Masks'):
        CALLS[cls + '.copy'] = (z, lambda z: z.copy())
    if z in ('x', 'v', 'g', 'dx', 'gx'):
        s = 's' if z == 'x' else 'sk'                                               # a number for each element of the stack
        CALLS.update({cls + '.__neg__': (z, lambda z: -z), cls + '.__mul__': (z + ' ' + s, lambda z, s: z * s),
                      cls + '.__rmul__': (z, lambda z: 2.0 * z), cls + '.__truediv__': (z + ' ' + s, lambda z, s: z / s)})
    if z in ('dx', 'gx'):
        CALLS.update({cls + '.__add__': (z, lambda z: z + z), cls + '.__sub__': (z, lambda z: z - z),
                      cls + '.zeros': ('x', lambda x, cls=cls: getattr(ut3, cls).zeros(x, K))})
    if z in ('v', 'g'):
        CALLS.update({cls + '.sum_tangents': (z, lambda z: z.sum_tangents()), cls + '.unstack_tangents': (z, lambda z: z.unstack_tangents()),
                      cls + '.zeros': ('frame', lambda frame, cls=cls: getattr(ut3, cls).zeros(frame, K)),
                      cls + '.zeros_like': (z, lambda z: type(z).zeros_like(z))})

CALLS.update({
    'UT3Supercores.direct_sum': ('x y', lambda x, y: x.direct_sum(y)),
    'UT3Supercores.elementwise_product': ('x y', lambda x, y: x.elementwise_product(y)),
    'UT3Supercores.direct_sum_stack': ('x', lambda x: x.direct_sum_stack()),
    'UT3Supercores.narrowed': ('x', lambda x: x.narrowed(n=3, r=4)),
    'UT3Supercores.unscale_modes': ('x scales', lambda x, scales: x.unscale_modes(scales)),
    'UT3Masks.direct_sum': ('m my', lambda m, my: m.direct_sum(my)),
    'UT3Masks.kronecker': ('m my', lambda m, my: m.kronecker(my)),
    'UT3Masks.direct_sum_stack': ('m', lambda m: m.direct_sum_stack()),
    'UT3Masks.narrowed': ('m', lambda m: m.widened(n=6, r=7).narrowed(n=4, r=5)),
    **{'UT3Masks.' + name: ('m', lambda m, name=name: getattr(m, name)) for name in ('tucker_ranks', 'tt_ranks')},
    **{'UT3FrameMasks.' + name: ('fm', lambda fm, name=name: getattr(fm, name)) for name in ('down_ranks', 'up_ranks', 'left_ranks', 'right_ranks')},
    'UT3BasePointSupercores.as_tangent': ('p', lambda p: p.as_tangent()),
    'PackedVectors.pack': ('ww_list', lambda vectors: ut3.PackedVectors.pack(vectors, N=6)),
    'PackedVectors.unpack': ('ww', lambda ww: ww.unpack()),
    'PackedVectors.allclose': ('ww ww', lambda a, b: a.allclose(b)),

    **named('MANIFOLD.', 'x m', 'base_point', MAN),
    **named('MANIFOLD.', 'v v fm', 'inner', MAN),
    **named('MANIFOLD.', 'v fm', 'norm', MAN),
    **named('MANIFOLD.', 'g fm', 'riesz', MAN),
    **named('MANIFOLD.', 'p v fm', 'retract', MAN),
    **named('MANIFOLD.', 'v frame fm fm', 'transport', MAN),
    **named('MANIFOLD.', 'frame y fm my', 'project_ambient', MAN),
    'MANIFOLD.project_ambient, joined with matrices': ('frame y fm my M MC', MAN.project_ambient),
    'MANIFOLD.randn': ('frame fm', lambda frame, fm: MAN.randn(frame, fm, K)),
    'MANIFOLD.randn, entrywise': ('frame fm', lambda frame, fm: MAN.randn(frame, fm, K, entrywise=True, zero_padding=False)),

    **named('shared MANIFOLD.', 'x m', 'base_point', SHARED_MAN),
    **named('shared MANIFOLD.', 'p fm', 'shared_frame_data', SHARED_MAN),
    **named('shared MANIFOLD.', 'v v fm', 'inner', SHARED_MAN),
    **named('shared MANIFOLD.', 'v fm', 'norm', SHARED_MAN),
    **named('shared MANIFOLD.', 'p g fm', 'riesz', SHARED_MAN),
    **named('shared MANIFOLD.', 'p v fm', 'project_tied retract', SHARED_MAN),
    **named('shared MANIFOLD.', 'v p fm fm', 'transport', SHARED_MAN),
    **named('shared MANIFOLD.', 'p y fm my', 'project_ambient', SHARED_MAN),
    'shared MANIFOLD.project_ambient, joined with matrices': ('p y fm my M MC data', SHARED_MAN.project_ambient),
    'shared MANIFOLD.riesz, given the companion': ('p g fm data', SHARED_MAN.riesz),
    'shared MANIFOLD.retract, given the companion': ('p v fm data', SHARED_MAN.retract),
    'shared MANIFOLD.randn': ('p fm', lambda p, fm: SHARED_MAN.randn(p, fm, K)),
})
for name, geometry in (('COREWISE.', CORE), ('shared COREWISE.', SHARED_CORE)):
    CALLS.update({**named(name, 'x m', 'base_point', geometry), **named(name, 'dx dx m', 'inner', geometry), **named(name, 'dx m', 'norm', geometry),
                  **named(name, 'gx m', 'riesz', geometry), **named(name, 'x dx m', 'retract', geometry),
                  name + 'randn': ('x m', lambda x, m, geometry=geometry: geometry.randn(x, m, K))})


# ----------------------------------------------------------------------------------------------------------------------------------------------------
# The calls that need the values of the masks, and what has no row
# ----------------------------------------------------------------------------------------------------------------------------------------------------
NEEDS_THE_MASKS = {
    # the ranks are sizes of ragged cores
    'to_t3': ('x m', ut3.to_t3),
    'to_t3frame': ('frame fm', ut3.to_t3frame),
    'to_t3basepoint': ('p fm', ut3.to_t3basepoint),
    'to_t3tangent': ('v fm', ut3.to_t3tangent),
    'to_t3cotangent': ('g fm', ut3.to_t3cotangent),
    'to_t3corewisetangent': ('dx m', ut3.to_t3corewisetangent),
    'to_t3corewisecotangent': ('gx m', ut3.to_t3corewisecotangent),
    'from_t3corewisetangent': ('tdx x m', ut3.from_t3corewisetangent),
    'from_t3corewisecotangent': ('tgx x m', ut3.from_t3corewisecotangent),
    # where the new slots go depends on where the old ones are
    'UT3Masks.augmented': ('m', lambda m: m.augmented((3, 4, 5), (2, 6, 5, 3), n=9, r=9)),
    # an open leg is an axis of the dense tensor over its real slots
    'to_dense, open legs': ('x1 m1', lambda x, m: ut3.to_dense(x, m, 'open', 'open')),
    'tangent_to_dense, open legs': ('v1 fm1', lambda v, fm: ut3.tangent_to_dense(v, fm, 'open', 'open')),
    # an index is compared with them, and a completion is drawn on the host by the ranks
    'tangent_unit': ('frame fm', lambda frame, fm: ut3.tangent_unit(frame, (False, 0, (int(np.argmax(problem()['fm'].up_mask[0].all(axis=0))), 0)), fm)),
    'augmented_base_point': ('xs ms', lambda x, m: ut3.augmented_base_point(x, m, (4, 4, 3), (1, 4, 4, 1), (7, 7, 8, 8))),
    'augmented_base_point, shared': ('xs ms', lambda x, m: ut3.augmented_base_point(x, m, (4, 4, 3), (1, 4, 4, 1), (7, 7, 8, 8), SHARING)),
}

NO_ROW = {name: reason for reason, names in {
    'compiles a program itself': 'aligned_augmented_frame',
    'gives Python numbers, a decision between fits': 'continuation_ranks',
    'gives a Python bool or a Python int': 'corewise_equal data_size PackedVectors.corewise_equal tangent_space_dimension frame_has_tangent_space_ranks',
    'a file': 'save load',
    'makes a geometry; no arrays': 'shared',
    'refuses the operation, and names the function to use': 'UT3Supercores.__add__ UT3Supercores.__sub__ UT3TangentSupercores.__add__ '
                                                           'UT3TangentSupercores.__sub__ UT3CotangentSupercores.__add__ UT3CotangentSupercores.__sub__',
    # a member written with a star is that of every class
    'read from the shapes': '*.d *.n *.r *.N *.nD *.nU *.rL *.rR *.size *.shape *.stack_shape *.tangent_stack_shape *.coordinate_shapes *.uniform_structure '
                            '*.contains_jax *.groups',
    'a field, or a part of one': '*.data *.supercores *.parts *.plain *.dot *.tilde *.tilde_dot *.sharing *.tucker_centers *.tt_centers *.tucker_coordinates '
                                 '*.tt_coordinates',
    'checks shapes, when an object is made': '*.validate',
    'moves the numbers between the host and jax': '*.to_numpy *.to_jax',
}.items() for name in names.split()}


# ----------------------------------------------------------------------------------------------------------------------------------------------------
# The tests
# ----------------------------------------------------------------------------------------------------------------------------------------------------
def trace(call, inputs):
    """What ``call(*inputs)`` returns when jax traces it: with a tracer in place of each number that depends on ``inputs``."""
    import jax
    arrays, tree = jax.tree_util.tree_flatten(inputs)         # jax 0.4.30 would rebuild UT3Masks from placeholders that it refuses
    seen = []
    jax.make_jaxpr(lambda *tracers: seen.append(call(*jax.tree_util.tree_unflatten(tree, tracers))))(*arrays)
    return seen[0]


def check(test, got, want, all_on_jax):
    """``got``, from a trace, is what ``want`` is, from numpy: the same tree of objects, its numbers on jax. What is computed from masks on the host alone,
    booleans and ranks, stays there: only with ``all_on_jax`` must they be on jax too."""
    import jax
    test.assertEqual(jax.tree_util.tree_structure(got), jax.tree_util.tree_structure(want))
    for leaf in jax.tree_util.tree_leaves(got):
        if all_on_jax or not isinstance(leaf, (np.ndarray, np.generic)) or np.issubdtype(leaf.dtype, np.inexact):
            test.assertIsInstance(leaf, jax.Array)


def check_row(test, row, given, masks, closed_over=False):
    """``row`` can be traced, and returns in kind what it returns in numpy. ``given``: the inputs by name. ``masks``: the names of those that are masks;
    ``closed_over``: they are not traced."""
    names, call = row[0].split(), row[1]
    traced = [name for name in names if not (closed_over and name in masks)]

    def on_tracers(*arrays):
        tracers = iter(arrays)
        return call(*(next(tracers) if name in traced else given[name] for name in names))
    check(test, trace(on_tracers, [given[name] for name in traced]), call(*(given[name] for name in names)), all_on_jax=bool(masks & set(traced)))


def setUpModule():
    if not common.jax_available:
        raise unittest.SkipTest('jax not available')


class JaxTestCase(unittest.TestCase):
    """In double precision."""

    def setUp(self):
        import jax
        self.addCleanup(jax.config.update, 'jax_enable_x64', jax.config.jax_enable_x64)
        jax.config.update('jax_enable_x64', True)
        np.random.seed(0)


class TestTracing(JaxTestCase):

    @classmethod
    def setUpClass(cls):
        cls.given = problem()

    def test_the_masks_are_data(self):
        for name, row in CALLS.items():
            if name != 'UT3Masks.narrowed':
                with self.subTest(name):
                    check_row(self, row, self.given, MASKS)

    @unittest.expectedFailure
    def test_narrowed_where_the_masks_are_data(self):
        """It asks with an ``if`` whether a real slot would be dropped. The backend's ``ut3_narrowed`` skips that question where the masks are traced."""
        check_row(self, CALLS['UT3Masks.narrowed'], self.given, MASKS)

    def test_the_masks_are_constants(self):
        for name, row in {**CALLS, **NEEDS_THE_MASKS}.items():
            if MASKS & set(row[0].split()):
                with self.subTest(name):
                    check_row(self, row, self.given, MASKS, closed_over=True)

    def test_constructors(self):
        for name, call in CONSTRUCTORS.items():
            with self.subTest(name):
                check(self, trace(lambda: call(use_jax=True), []), call(use_jax=False), all_on_jax=False)

    def test_what_needs_the_masks_refuses_traced_ones(self):
        """By an error of the library. One of jax, raised where a value is missing, would be the mistake that this file looks for."""
        import jax
        for name, (inputs, call) in NEEDS_THE_MASKS.items():
            with self.subTest(name):
                with self.assertRaises((TypeError, ValueError)) as caught:
                    trace(call, [self.given[z] for z in inputs.split()])
                self.assertNotIsInstance(caught.exception, jax.errors.JAXTypeError)

    def test_every_public_name_is_here(self):
        here = {name.split(',')[0] for name in {**CALLS, **CONSTRUCTORS, **NEEDS_THE_MASKS}}
        geometries = {'MANIFOLD': MAN, 'shared MANIFOLD': SHARED_MAN, 'COREWISE': CORE, 'shared COREWISE': SHARED_CORE}
        operators = ['__neg__', '__add__', '__sub__', '__mul__', '__rmul__', '__truediv__']
        public = lambda cls: [name for name in dir(cls) if not name.startswith('_') or name in operators]
        names = [name for name in ut3.__all__ if inspect.isfunction(getattr(ut3, name))]
        for cls in ut3.__all__:
            if inspect.isclass(getattr(ut3, cls)) and getattr(ut3, cls) not in map(type, geometries.values()):
                names += ['%s.%s' % (cls, name) for name in public(getattr(ut3, cls))]
        for geometry in geometries:
            names += ['%s.%s' % (geometry, name) for name in public(type(geometries[geometry]))]
        self.assertEqual([name for name in names if not {name, '*.' + name.split('.')[-1]} & (here | set(NO_ROW))], [])
        self.assertEqual(sorted(name for name in here if name not in names), [])                   # nor a row of what is gone


if __name__ == '__main__':
    unittest.main()
