"""Stage A1 of the matcher arc: the ten worked examples (WORKED_EXAMPLES.md), run.

For each example: the `match_types` call the example shows, on real objects built by the library; what was
deduced; and at least one refusal with its full message. Examples 3 and 10 have no call of their own (a body that
is one `jet_contract`; a helper that only validates): for them the script shows what the example says replaces
the call. Nothing in the library calls `match_types` yet; the calls here stand where a function's first line
would.

Run from the repository root:

    PYTHONPATH=$PWD python dev/validator/demo_worked_examples.py > dev/validator/demo_worked_examples.out.txt
"""
import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.tv_operations as tv_operations
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.sampling.probing as probing
from t3toolbox.backend.base.type_patterns import match_types, type_pattern
from t3toolbox.backend.algebra.algebra_types import (
    T3, UNIFORM_T3, FRAME, CENTERS, COORDINATES, MODE_SIZES, TUCKER_RANKS, TT_RANKS, METRIC_BOUNDARY,
    TANGENT_LEFT_BOUNDARY, TANGENT_RIGHT_BOUNDARY)
from t3toolbox.backend.sampling.sampling_types import INPUT_JETS, SAMPLING_LEFT_BOUNDARY, SAMPLING_RIGHT_BOUNDARY


def title(text):
    print('\n' + '=' * 110 + '\n' + text + '\n' + '=' * 110)


def show(s, *names):
    """The named values of a TypeMatch, then its tags, pads and alternatives taken."""
    print('    deduced: ' + ',  '.join('%s = %s' % (name, s[name]) for name in names))
    for label, mapping in (('tags', s.tags), ('took', s.took)):
        if mapping:
            print('    %s:    %s' % (label, dict(mapping)))
    if s.pads:
        print('    pads:    %s' % {argument: dict(pads) for argument, pads in s.pads.items()})


def refused(what, call):
    """Run a call that must be refused, and print the refusal in full."""
    try:
        call()
    except (TypeError, ValueError, SyntaxError, KeyError) as error:
        message = error.args[0] if isinstance(error, KeyError) else str(error)
        print('\n  refused (%s): %s\n    %s: %s' % (type(error).__name__, what, type(error).__name__,
                                                    message.replace('\n', '\n    ')))
        return
    raise AssertionError('not refused: %s' % what)


np.random.seed(0)

# ------------------------------------------------------------------------------------------------------------
title('1. t3_zeros: integer arguments that carry sizes')


def parse_t3_zeros(shape, tucker_ranks, tt_ranks, stack_shape=()):
    return match_types('t3_zeros', shape=(shape, MODE_SIZES), tucker_ranks=(tucker_ranks, TUCKER_RANKS),
                       tt_ranks=(tt_ranks, TT_RANKS), stack_shape=(stack_shape, 'value=C'))


print("  match_types('t3_zeros', shape=(shape, MODE_SIZES), tucker_ranks=(tucker_ranks, TUCKER_RANKS),\n"
      "              tt_ranks=(tt_ranks, TT_RANKS), stack_shape=(stack_shape, 'value=C'))")
print('  MODE_SIZES = %s;  TUCKER_RANKS = %s;  TT_RANKS = %s' % (MODE_SIZES.text, TUCKER_RANKS.text, TT_RANKS.text))
show(parse_t3_zeros((10, 11, 12), (3, 4, 5), (1, 2, 6, 1), [2]), 'd', 'C', 'N', 'n', 'r')
print('    (stack_shape was the list [2]: a sequence in, a tuple out)')
refused('tucker_ranks one short (today: a T3 with a mode dropped)',
        lambda: parse_t3_zeros((10, 11, 12), (3, 4), (1, 2, 6, 1)))
refused('shape one short (today: 2 Tucker cores and 3 TT cores)',
        lambda: parse_t3_zeros((10, 11), (3, 4, 5), (1, 2, 6, 1)))
refused('tt_ranks one short (today: an IndexError)', lambda: parse_t3_zeros((10, 11, 12), (3, 4, 5), (1, 2, 6)))
refused('tt_ranks one long (today: ignored)', lambda: parse_t3_zeros((10, 11, 12), (3, 4, 5), (1, 2, 6, 1, 1)))

# ------------------------------------------------------------------------------------------------------------
title('2. left_svd: one array over any leading axes')

G = np.random.randn(2, 3, 4, 5, 6)
print("  match_types('left_svd', G0_i_a_j=(G0_i_a_j, 'shape=stack+(i, a, j)'))        G0_i_a_j.shape = %s" % (G.shape,))
s = match_types('left_svd', G0_i_a_j=(G, 'shape=stack+(i, a, j)'))
show(s, 'stack', 'i', 'a', 'j')
U, ss, Vt = linalg.left_svd(G)
print('  the returns of the real left_svd, against the return comments (the kept rank x is bound by them):')
s = match_types('left_svd', G0_i_a_j=(G, 'shape=stack+(i, a, j)'), U=(U, 'U: shape=stack+(i, a, x)'),
                ss=(ss, 'ss: shape=stack+(x,)'), Vt=(Vt, 'Vt: shape=stack+(x, j)'))
show(s, 'stack', 'i', 'a', 'j', 'x')
refused('a matrix', lambda: match_types('left_svd', G0_i_a_j=(np.zeros((4, 5)), 'shape=stack+(i, a, j)')))
refused('a list of arrays', lambda: match_types('left_svd', G0_i_a_j=([G, G], 'shape=stack+(i, a, j)')))

# ------------------------------------------------------------------------------------------------------------
title('3. nu_step: a body that is one jet_contract (no match_types call; its comments stay)')

print('  The comments, as they read after the arc, parsed with type_pattern:')
NU_STEP = {
    'nu_PWKCb': 'the carry: shape=F+W+K+C+(rb,)',
    'G_Caib':   'a TT core: shape=C+(ra, n, rb)',
    'xi_PWCi':  'the leaf of site i: shape=F_leaf+~W+C+(n,); F_leaf = min(F_in, F)',
    'return':   'shape=F+W+K+C+(ra,)',
}
for argument, text in NU_STEP.items():
    p = type_pattern(text)
    print('    %-9s  name=%r  body=%s  note=%r' % (argument, p.name, p.text.split(': ')[-1].split(';')[0], p.note))

x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (1, 2, 6, 1), stack_shape=(2,))
order = (2,)
F = tuple(n + 1 for n in order)
ww = [np.random.randn(2, 7, N) for N in x.shape]                    # F_in[i] = (2,), W = (7,)
print('\n  The values the step is handed are read from the parse of its caller, the function that takes x and ww:')
print("  match_types('t3_apply', x=(x, T3), ww=(ww, INPUT_JETS), given={'F': F})")
s = match_types('t3_apply', x=(x.data, T3), ww=(ww, INPUT_JETS), given={'F': F})
show(s, 'd', 'F', 'F_in', 'W', 'C', 'n', 'r')
i = 1
print('    so at site i = %d the step has: C = %s, (ra, n, rb) = (r[i], n[i], r[i+1]) = %s, W = %s, F = %s, F_leaf = %s'
      % (i, s['C'], (s['r'][i], s['n'][i], s['r'][i + 1]), s['W'], s['F'],
         tuple(min(a, b) for a, b in zip(s['F_in'][i], s['F']))))
refused('input jets on other mode sizes than the T3',
        lambda: match_types('t3_apply', x=(x.data, T3),
                            ww=([np.random.randn(2, 7, N) for N in (10, 11, 13)], INPUT_JETS), given={'F': F}))

# ------------------------------------------------------------------------------------------------------------
title('4. tt_zipper_left_to_right: two chains, a boundary, two forms')

ZIPPER_A = 'ragged or uniform, len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])'
ZIPPER_B = 'ragged or uniform, len=d, elm_shape=C+(rB[i], n[i], rB[i+1])'
ZIPPER_LEFT = "'ones' | None | (r,) | C+(r,)"
ZIPPER_START = 'None | shape=K+C+(rA[0], rB[0])'


def parse_zipper(coresA, coresB, left_boundary='ones', start=None):
    return match_types('tt_zipper_left_to_right', coresA=(coresA, ZIPPER_A), coresB=(coresB, ZIPPER_B),
                       left_boundary=(left_boundary, ZIPPER_LEFT), start=(start, ZIPPER_START))


a = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (2, 4, 3, 1), stack_shape=(6, 2))    # K + C = (6, 2)
b = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (2, 2, 6, 1), stack_shape=(2,))      # C = (2,)
print("  match_types('tt_zipper_left_to_right', coresA=(coresA, %r),\n"
      "              coresB=(coresB, %r),\n"
      "              left_boundary=(left_boundary, %r), start=(start, %r))"
      % (ZIPPER_A, ZIPPER_B, ZIPPER_LEFT, ZIPPER_START))
print('  chain A at K+C = (6, 2), chain B at C = (2,); left_boundary a vector per stack element:')
s = parse_zipper(a.tt_cores, b.tt_cores, left_boundary=np.ones((2, 2)))
show(s, 'd', 'K', 'C', 'n', 'rA', 'rB', 'r')
print('    the note "None or a vector needs rA[0] = rB[0]" is one line on this result: %s'
      % (s['rA'][0] == s['rB'][0] == s['r']))
print('  both chains as supercores (the uniform form), the left end open:')
ua, ub = ut3.UniformTuckerTensorTrain.from_t3(a), ut3.UniformTuckerTensorTrain.from_t3(b)
s = parse_zipper(ua.tt_supercore, ub.tt_supercore, left_boundary=None)
show(s, 'd', 'K', 'C')
refused('a tuple of cores for A and a supercore for B (45 calls do this today: ut3_linalg.py:465)',
        lambda: parse_zipper(a.tt_cores, ub.tt_supercore))
refused('chains that disagree on a Tucker rank',
        lambda: parse_zipper(a.tt_cores, t3.TuckerTensorTrain.randn((10, 11, 12), (3, 7, 5), (2, 2, 6, 1),
                                                                    stack_shape=(2,)).tt_cores))

# ------------------------------------------------------------------------------------------------------------
title('5. tv_retract: a frame, centers, coordinates')

x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (1, 2, 6, 1), stack_shape=(2,))      # C = (2,)
point = bvf.t3_orthogonal_representations(x)
tangent = t3m.MANIFOLD.randn(point.frame, tangent_stack_shape=(7,))                           # K = (7,)
frame, centers, coordinates = point.frame.data, point.centers, tangent.coordinates
print("  match_types('tv_retract', frame=(frame, FRAME), centers=(centers, CENTERS),\n"
      "              coordinates=(coordinates, COORDINATES))")
for name, pattern in (('FRAME', FRAME), ('CENTERS', CENTERS), ('COORDINATES', COORDINATES)):
    print('  %-11s = %s' % (name, pattern.text))
s = match_types('tv_retract', frame=(frame, FRAME), centers=(centers, CENTERS), coordinates=(coordinates, COORDINATES))
show(s, 'd', 'K', 'C', 'N', 'nD', 'nU', 'rL', 'rR')
d = s['d']
print("    the point's TT ranks, written out (no derived family): s['rL'][:d] + (s['rR'][d],) = %s"
      % (s['rL'][:d] + (s['rR'][d],),))
other_point = bvf.t3_orthogonal_representations(
    t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (1, 2, 6, 1), stack_shape=(3,)))
other = t3m.MANIFOLD.randn(other_point.frame, tangent_stack_shape=(7,))
refused("coordinates whose stack does not end in the frame's",
        lambda: match_types('tv_retract', frame=(frame, FRAME), centers=(centers, CENTERS),
                            coordinates=(other.coordinates, COORDINATES)))
refused('the parts of the frame out of order',
        lambda: match_types('tv_retract', frame=((frame[0], frame[2], frame[1], frame[3]), FRAME),
                            centers=(centers, CENTERS), coordinates=(coordinates, COORDINATES)))

# ------------------------------------------------------------------------------------------------------------
title('6. tv_to_dense: a boundary with three stacks, legs in the return')

x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (2, 2, 6, 3), stack_shape=(2,))      # legs of sizes 2 and 3
point = bvf.t3_orthogonal_representations(x, left_boundary=None, right_boundary=None)
tangent = t3m.MANIFOLD.randn(point.frame, tangent_stack_shape=(7,), left_boundary=None, right_boundary=None)
frame, coordinates = point.frame.data, tangent.coordinates
TO_DENSE_RETURN = 'shape=K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]'


def parse_to_dense(left_boundary, right_boundary):
    dense = tv_operations.tv_to_dense(frame, coordinates, left_boundary, right_boundary)
    return match_types('tv_to_dense', frame=(frame, FRAME), coordinates=(coordinates, COORDINATES),
                       left_boundary=(left_boundary, TANGENT_LEFT_BOUNDARY),
                       right_boundary=(right_boundary, TANGENT_RIGHT_BOUNDARY), result=(dense, TO_DENSE_RETURN)), dense


print("  match_types('tv_to_dense', frame=(frame, FRAME), coordinates=(coordinates, COORDINATES),\n"
      "              left_boundary=(left_boundary, TANGENT_LEFT_BOUNDARY),\n"
      "              right_boundary=(right_boundary, TANGENT_RIGHT_BOUNDARY), result=(dense, %r))" % TO_DENSE_RETURN)
print('  TANGENT_LEFT_BOUNDARY = %s' % TANGENT_LEFT_BOUNDARY.text)
print('  (the result of the real tv_to_dense is matched in the same call, as the test mode of stage A2 will)')
for label, left, right in (("'ones', 'ones'", 'ones', 'ones'), ('None, None', None, None),
                           ('(rL[0],) and C+(rR[d],)', np.ones(2), np.ones((2, 3))),
                           ('K+C+(rL[0],) and None', np.ones((7, 2, 2)), None)):
    s, dense = parse_to_dense(left, right)
    print('\n  left_boundary, right_boundary = %s:   the result has shape %s' % (label, dense.shape))
    show(s, 'K', 'C', 'rL', 'rR')
refused('a left vector of the wrong size', lambda: match_types(
    'tv_to_dense', frame=(frame, FRAME), coordinates=(coordinates, COORDINATES),
    left_boundary=(np.ones(5), TANGENT_LEFT_BOUNDARY), right_boundary=('ones', TANGENT_RIGHT_BOUNDARY)))
refused('a left vector with a stack that is none of the listed forms', lambda: match_types(
    'tv_to_dense', frame=(frame, FRAME), coordinates=(coordinates, COORDINATES),
    left_boundary=(np.ones((4, 7, 2, 2)), TANGENT_LEFT_BOUNDARY), right_boundary=('ones', TANGENT_RIGHT_BOUNDARY)))
refused("a string that is not 'ones'", lambda: match_types(
    'tv_to_dense', frame=(frame, FRAME), coordinates=(coordinates, COORDINATES),
    left_boundary=('zeros', TANGENT_LEFT_BOUNDARY), right_boundary=('ones', TANGENT_RIGHT_BOUNDARY)))

# ------------------------------------------------------------------------------------------------------------
title('7. probe_data_metric: Y* to Y, two forms, two weights')

DATA_METRIC_R = 'r: Y*, ragged or uniform, len=d, elm_shape=F+W+K+C+(N[i],)'
DATA_METRIC_FULL_WEIGHT = 'ragged or uniform, None | len=d, elm_shape=F+~W+~K+~C+(N[i],)'


def parse_data_metric(order, r, block_weight, full_weight, minibatch_scale):
    return match_types('probe_data_metric', r=(r, DATA_METRIC_R), block_weight=(block_weight, 'None | shape=(d,)+F'),
                       full_weight=(full_weight, DATA_METRIC_FULL_WEIGHT),
                       minibatch_scale=(minibatch_scale, 'None | shape=()'),
                       given={'F': tuple(n + 1 for n in order)},
                       notes={'full_weight': 'A weight the same for every sample has an axis of 1 in place of W.'})


order, sizes = (2,), (10, 11, 12)
r = [np.random.randn(3, 7, 5, 2, N) for N in sizes]                 # F = (3,), then W, K, C = (7,), (5,), (2,)
full = [np.random.rand(3, 1, 1, 2, N) for N in sizes]
print("  match_types('probe_data_metric', r=(r, %r),\n"
      "              block_weight=(block_weight, 'None | shape=(d,)+F'),\n"
      "              full_weight=(full_weight, %r),\n"
      "              minibatch_scale=(minibatch_scale, 'None | shape=()'), given={'F': tuple(n + 1 for n in order)})"
      % (DATA_METRIC_R, DATA_METRIC_FULL_WEIGHT))
s = parse_data_metric(order, r, np.ones((3, 3)), full, 2.0)
show(s, 'd', 'F', 'N', 'W+K+C')
refused("asking the result for W (the function cannot tell W from K from C: it is on the list of unpinned splits)",
        lambda: s['W'])
print('\n  the packed form, with no weights:')
show(parse_data_metric(order, ut3.PackedVectors.pack(r).array, None, None, None), 'd', 'F', 'W+K+C')
refused('a full weight with an axis neither 1 nor the size',
        lambda: parse_data_metric(order, r, None, [np.random.rand(3, 7, 4, 2, N) for N in sizes], None))
refused('a ragged r whose arrays disagree on the stack (a check gained)',
        lambda: parse_data_metric(order, r[:2] + [np.random.randn(3, 7, 5, 4, 12)], None, None, None))
refused('a packed full weight with a ragged r',
        lambda: parse_data_metric(order, r, None, ut3.PackedVectors.pack(full).array, None))
refused('a block weight of another shape', lambda: parse_data_metric(order, r, np.ones((3, 2)), None, None))

# ------------------------------------------------------------------------------------------------------------
title('8. tv_probe_transpose: a c in Y, the result in X*')

x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (2, 2, 6, 1), stack_shape=(2,))      # a left leg of size 2
point = bvf.t3_orthogonal_representations(x, left_boundary=None)
frame = point.frame.data
order = (1,)
F = tuple(n + 1 for n in order)
ww = [np.random.randn(2, 7, N) for N in x.shape]                                              # F_in[i] = (2,), W = (7,)
PROBE_C = 'c: P*⊗V_i, len=d, elm_shape=F+W+K+C+[(rL[0],)]+(N[i],)+[(rR[d],)]'
V_BLOCKS = 'V blocks: X*, len=d, elm_shape=[W if not sum_over_samples]+K+C+(nU[i], N[i])'
H_BLOCKS = 'H blocks: X*, len=d, elm_shape=[W if not sum_over_samples]+K+C+(rL[i], nD[i], rR[i+1])'
LEFT, RIGHT = SAMPLING_LEFT_BOUNDARY.renamed(r='rL'), SAMPLING_RIGHT_BOUNDARY.renamed(r='rR')


def parse_probe_transpose(c, sum_over_samples, left_boundary, right_boundary, with_returns=True):
    returns = {}
    if with_returns:
        V, H = probing.tv_probe_transpose(frame, ww, c, order, sum_over_samples, left_boundary, right_boundary)
        returns = {'V': (V, V_BLOCKS), 'H': (H, H_BLOCKS)}
    return match_types('tv_probe_transpose', frame=(frame, FRAME), ww=(ww, INPUT_JETS), c=(c, PROBE_C),
                       left_boundary=(left_boundary, LEFT), right_boundary=(right_boundary, RIGHT),
                       given={'F': F, 'sum_over_samples': sum_over_samples}, **returns)


print("  match_types('tv_probe_transpose', frame=(frame, FRAME), ww=(ww, INPUT_JETS),\n"
      "              c=(c, %r),\n"
      "              left_boundary=(left_boundary, SAMPLING_LEFT_BOUNDARY.renamed(r='rL')),\n"
      "              right_boundary=(right_boundary, SAMPLING_RIGHT_BOUNDARY.renamed(r='rR')),\n"
      "              given={'F': F, 'sum_over_samples': sum_over_samples},\n"
      "              V=(V, %r),\n"
      "              H=(H, %r))" % (PROBE_C, V_BLOCKS, H_BLOCKS))
print('  INPUT_JETS = %s' % INPUT_JETS.text)
print('  (V, H are what the real tv_probe_transpose returned, matched in the same call)')
print('\n  the left end open (c carries the leg), a stack K = (5,) of c, summed over the samples:')
c = [np.random.randn(2, 7, 5, 2, 2, N) for N in x.shape]            # F+W+K+C+(rL[0],)+(N[i],)
s = parse_probe_transpose(c, True, None, 'ones')
show(s, 'd', 'F', 'W', 'K', 'C', 'rL', 'rR')
print('\n  both ends closed, the left with a vector per sample; W kept:')
c = [np.random.randn(2, 7, 5, 2, N) for N in x.shape]               # F+W+K+C+(N[i],)
s = parse_probe_transpose(c, False, np.ones((7, 2, 2)), 'ones')
show(s, 'W', 'K', 'C')
refused('a c without the open leg, refused in the name of c',
        lambda: parse_probe_transpose(c, True, None, 'ones', with_returns=False))
refused('a c on other mode sizes',
        lambda: parse_probe_transpose([np.random.randn(2, 7, 5, 2, N) for N in (10, 11, 13)], True, 'ones', 'ones',
                                      with_returns=False))

# ------------------------------------------------------------------------------------------------------------
title('9. t3_to_ut3: the converter')

x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (1, 2, 6, 1), stack_shape=(2,))
ux = ut3_conversions.t3_to_ut3(x.data, N=14)                        # the mode sizes padded to 14
print("  match_types('t3_to_ut3', x=(x, T3), result=(result, UNIFORM_T3))")
print('  T3         = %s' % T3.text)
print('  UNIFORM_T3 = %s' % UNIFORM_T3.text)
s = match_types('t3_to_ut3', x=(x.data, T3), result=(ux, UNIFORM_T3))
show(s, 'd', 'C', 'N', 'n', 'r')
print('  the uniform object alone: the pads, the true mode sizes from its shape tuple, and no true ranks:')
s = match_types('ut3_something', x=(ux, UNIFORM_T3))
show(s, 'd', 'C', 'N')
print("    'n' in s.sizes: %s,  'r' in s.sizes: %s" % ('n' in s.sizes, 'r' in s.sizes))
refused('asking for a true rank', lambda: s['r'])
refused('a shape tuple with a mode size beyond the padded width',
        lambda: match_types('ut3_something', x=((ux[0], ux[1], (10, 11, 15), ux[3]), UNIFORM_T3)))
refused('a mask that is not boolean',
        lambda: match_types('ut3_something', x=((ux[0], ux[1], ux[2], (ux[3][0].astype(float), ux[3][1])), UNIFORM_T3)))
refused('the ragged cores where the uniform object is due',
        lambda: match_types('ut3_something', x=(x.data, UNIFORM_T3)))

# ------------------------------------------------------------------------------------------------------------
title('10. fv_require_legs_open_or_size_one: a helper that only validates (no call of its own)')

METRIC_NEEDS_OPEN_LEG = 'the metric of a frame is that of the tensors with their boundary legs open'


def require_open_or_size_one(who, end, is_open, size, why):
    """What is left of the helper: plain values in, the reason as words. (Demo only; stage B4 builds it.)"""
    if not is_open and size != 1:
        raise ValueError("%s: the %s leg has size %d and is closed with ones, and %s. Pass %s_boundary=None, or "
                         "squash the leg first." % (who, end, size, why, end))


def parse_inner(frame, left_boundary='ones', right_boundary='ones'):
    s = match_types('MANIFOLD.inner', frame=(frame, FRAME), left_boundary=(left_boundary, METRIC_BOUNDARY),
                    right_boundary=(right_boundary, METRIC_BOUNDARY),
                    notes={'left_boundary': 'A vector closes the leg, which changes the frame: squash it first.',
                           'right_boundary': 'A vector closes the leg, which changes the frame: squash it first.'})
    require_open_or_size_one('MANIFOLD.inner', 'left', s['left_open'], s['rL'][0], why=METRIC_NEEDS_OPEN_LEG)
    require_open_or_size_one('MANIFOLD.inner', 'right', s['right_open'], s['rR'][s['d']], why=METRIC_NEEDS_OPEN_LEG)
    return s


x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 5), (2, 2, 6, 1))                         # a left leg of size 2
frame = bvf.t3_orthogonal_representations(x, left_boundary=None).frame.data
print("  The helper's caller parses, with the boundary pattern of the metric family, METRIC_BOUNDARY = %s:"
      % METRIC_BOUNDARY.text)
print("  s = match_types('MANIFOLD.inner', frame=(frame, FRAME), left_boundary=(left_boundary, METRIC_BOUNDARY),\n"
      "                  right_boundary=(right_boundary, METRIC_BOUNDARY), notes={...})")
print("  require_open_or_size_one('MANIFOLD.inner', 'left', s['left_open'], s['rL'][0], why=METRIC_NEEDS_OPEN_LEG)")
s = parse_inner(frame, left_boundary=None)
show(s, 'd', 'rL', 'rR')
print("    the helper's values, read from the parse: left_open = %s, rL[0] = %d; right_open = %s, rR[d] = %d"
      % (s['left_open'], s['rL'][0], s['right_open'], s['rR'][s['d']]))
refused('an array as a boundary of the metric (the pattern, with the caller\'s note)',
        lambda: parse_inner(frame, left_boundary=np.ones(2)))
refused('the wide leg closed with ones (not the language: the one small function, on the parse result)',
        lambda: parse_inner(frame))
