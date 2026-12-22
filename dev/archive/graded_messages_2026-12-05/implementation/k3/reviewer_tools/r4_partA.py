#!/usr/bin/env python3
"""K3, fourth reviewer: r2_partA.py (the second reviewer's) brought to the signed-off prose §0 (revision 3).

Changed from r2_partA.py: the regexes of E1, E2 (`<d>` is the number), E5 (the parenthetical after the name) and A4
(`len(shape) = <d>`), M1, M2, M10; K2 is reached where it can be (the oracle's own sums of an apply `y` given as a
tuple: through the batch's `check` the outer checker answers first, with K2's words, which is not row K2); the rows
§0 adds in revisions 2 and 3, with their exact words: A5, A6, D3, R0 (batch), B0, R1u (ut3_entries, a bool and a
float packed index; a bool index through pack_batch is refused by pack_index's R1), A7, A8, D2b, E4 for a full weight,
R3 on every backend path; in B, the cases the design leaves to the batch (`d - 1`, `d + 1`: the batch does not know
`d`, D21 and R0) and `dense_entries` at `d - 1` (a stack, D21) are expected, not failures. Section E (new): the
mixed bool-and-integer sequence on the uniform layer (a recorded finding, printed, never failing).

    PYTHONPATH=<tree> python -B r4_partA.py [--section A,B,C,D,E] [--jax] [-v]

A  every row of the design's refusal table (prose_edits.md §0) with its exception type AND its exact words (a regex
   of the message up to its first ';' or the whole message, as the table writes it; `<given>` and `<d>` filled in).
B  the member rule on every backend path: one matrix, path x case. Every path must give the same verdict class per
   case (ACCEPT, or the rule's exception type); the forward and each transpose must accept exactly the same cases;
   an accepted case must give the dense value. Cases: the good forms (tuple, list, ints, nested lists, jax members),
   the bad members (two shapes in either order, Python bool, numpy bool, bool array, float, string, None, a slice,
   Ellipsis), the counts (empty tuple and list, d-1, d+1) and the containers (one (d,)+W array, a 0-d array, a jax
   array, a generator). With --jax, lists of tracers under jit through x.entries, t3_entries and the batch.
C  the batch's readers on a ragged index (tuple of arrays, list of lists, tuple of ints) and on what pack_batch
   returns, for W in (), (4,), (2, 3), d = 3 > b = 2: n_measurements, take (against a manual flat gather, member by
   member and row by row), take's form (a tuple; a packed one stays one array), and flat_draw on the packed batch.
D  each ragged face (t3_*, tv_* in probing/apply/entries __all__, not the ambient transposes or dense_*) given a
   uniform point or frame, with every other argument None: a TypeError naming 'ut3_sampling.u<face>' or
   'utv_sampling.u<face>' (so the layer is read FIRST), and that twin exists.
Exit 1 if any check fails; on a tree before part A most rows fail by design (run it there to see the paths work).
"""
import inspect
import re
import sys
import traceback

import numpy as np

import t3toolbox as t3
import t3toolbox.backend.apply as ba
import t3toolbox.backend.entries as be
import t3toolbox.backend.fitting as bfit
import t3toolbox.backend.jets as jets
import t3toolbox.backend.probing as bp
import t3toolbox.backend.sampling_definitions as sdef
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.uniform_fitting as ufit
import t3toolbox.backend.ut3_sampling as ut3s
import t3toolbox.backend.utv_sampling as utvs
import t3toolbox.frame_variations_format as bvf
import t3toolbox.manifold as t3m

try:
    import t3toolbox.backend.packing as packing
except ImportError:
    packing = None

ARGS = sys.argv[1:]
SECTIONS = ARGS[ARGS.index('--section') + 1].split(',') if '--section' in ARGS else ['A', 'B', 'C', 'D', 'E']
VERBOSE = '-v' in ARGS
JAX = '--jax' in ARGS
FAIL = []
N_OK = [0]


def check(ok, label, detail=''):
    if ok:
        N_OK[0] += 1
        if VERBOSE:
            print('ok    ', label)
    else:
        FAIL.append(label)
        print('FAIL  ', label, detail)


def outcome(f):
    try:
        return 'ACCEPT', f()
    except Exception as e:                                          # noqa: BLE001
        return type(e).__name__, str(e)


np.random.seed(0)
SHAPE = (4, 5, 6)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
T = x.to_dense()
ux = t3.UniformTuckerTensorTrain.from_t3(x)
frame, var = bvf.t3_orthogonal_representations(x)
v = t3m.T3Tangent(frame, var)
F4 = frame.data
IDX = (np.array([1, 3, 0, 2, 1, 3, 0]), np.array([0, 4, 4, 1, 2, 3, 0]), np.array([5, 2, 3, 0, 5, 1, 4]))  # W=(7,)
DENSE = T[IDX]
c7 = np.random.randn(7)
import t3toolbox.uniform_frame_variations_format as _ubv
_uf, _uv = _ubv.ut3_orthogonal_representations(ux) if hasattr(_ubv, 'ut3_orthogonal_representations') else (None, None)
UF = _uf.data if _uf is not None else None
uvar = _uv.data if _uv is not None else None
core_dirs = (tuple(np.random.randn(*np.shape(B)) for B in x.data[0]), tuple(np.random.randn(*np.shape(G))
                                                                          for G in x.data[1]))

# ------------------------------------------------------------------------------------------------------------- A
if 'A' in SECTIONS:
    print('== A: the refusal table, exception types and words')
    ww = [np.random.randn(7, n) for n in SHAPE]
    packed_ww = np.stack([np.pad(w, ((0, 0), (0, 6 - w.shape[-1]))) for w in ww])
    rows = np.stack(IDX)
    y_probe = [np.zeros((7, n)) for n in SHAPE]
    A_ROWS = [
        ('C1 x.probe(packed)', lambda: x.probe(packed_ww), 'TypeError',
         r'^vectors must be a tuple or a list of 3 arrays, one per mode, the i-th of shape W\+\(Ni,\) \(the ragged '
         r'form: check before packing, since a packed array has lost the widths N_i\); for one packed array use '
         r'packing\.unpack_vectors\(packed, mode_sizes\); got one array \(packed\)$'),
        ('C1 x.probe_ambient_transpose(packed)', lambda: x.probe_ambient_transpose(packed_ww, packed_ww), 'TypeError',
         r'^vectors must be a tuple or a list of .* for one packed array use packing\.unpack_vectors\(packed, '
         r'mode_sizes\); got one array \(packed\)$'),
        ('C1 x.apply_ambient_transpose(packed)', lambda: x.apply_ambient_transpose(packed_ww, c7), 'TypeError',
         r'^vectors must be a tuple or a list of .*unpack_vectors.*; got one array \(packed\)$'),
        ('C2 batch probe y packed', lambda: bfit.LeastSquaresBatch('probe', (), ww, np.stack(
            [np.pad(a, ((0, 0), (0, 6 - a.shape[-1]))) for a in y_probe])).check(SHAPE), 'TypeError',
         r'; for one packed array use packing\.unpack_vectors\(packed, mode_sizes\); got one array \(packed\)$'),
        ('C3 x.entries(rows)', lambda: x.entries(rows), 'TypeError',
         r"^index must be a tuple or a list of 3 integer arrays, one per mode, each of shape W \(numpy's "
         r"multi-index\); for one array of shape \(d,\)\+W, pass tuple\(index\); got one array \(packed\)$"),
        ('C3 v.entries(rows)', lambda: v.entries(rows), 'TypeError', r'^index must be a tuple or a list of 3 '),
        ('E1 t3_entries(rows)', lambda: be.t3_entries(x.data, rows), 'TypeError',
         r"^sampling_variables: on a ragged frame the entries index is a tuple or a list of 3 integer arrays, each "
         r"of shape W \(numpy's multi-index\); for one array of shape \(d,\)\+W, pass tuple\(index\); got one array "
         r"\(packed\)$"),
        ('E2 t3_probe(packed)', lambda: bp.t3_probe(x.data, packed_ww), 'TypeError',
         r'^sampling_variables: on a ragged frame the input jets are a tuple or a list of 3 arrays, one per mode; '
         r'for one packed array use packing\.unpack_vectors\(packed, mode_sizes\); got one array \(packed\)$'),
        ('E3 t3_entries(2 members)', lambda: be.t3_entries(x.data, IDX[:2]), 'ValueError',
         r'^sampling_variables: the entries index has one member per mode, d = 3; got 2$'),
        ('E4 engine probe y packed', lambda: sv.sampling_variables('probe', F4, ww, ('f',), y=np.zeros((3, 7, 6))),
         'TypeError', r'^sampling_variables: on a ragged frame .* of the probe kind is a tuple or a list of d arrays, '
                      r'one per mode; for one packed array use packing\.unpack_vectors\(packed, mode_sizes\); got '
                      r'one array \(packed\)$'),
        ('E4b engine apply y tuple', lambda: sv.sampling_variables('apply', F4, ww, ('f',), y=(np.zeros(7),)),
         'TypeError', r'^sampling_variables: .* of the apply kind is one array, of the type of z; got a tuple'),
        ('E5 probe_corewise_transpose(packed c)', lambda: x.probe_corewise_transpose(ww, np.zeros((3, 7, 6))),
         'TypeError', r'^sampling_variables: on a ragged frame the held \S+ \(the c of a transpose, the r of a Hessian\) '
                      r'is a tuple or a list of 3 arrays, one per '
                      r'mode; for one packed array use packing\.unpack_vectors\(packed, mode_sizes\); got one array '
                      r'\(packed\)$'),
        ('R1 t3_entries(float member)', lambda: be.t3_entries(x.data, (IDX[0] * 1.0, IDX[1], IDX[2])), 'ValueError',
         r'^sampling_variables: index\[0\] must be an integer array; got dtype float64$'),
        ('R1 dense_entries(bool)', lambda: be.dense_entries(T, (True, 0, 1)), 'ValueError',
         r'^dense_entries: index\[0\] must be an integer array; got dtype bool$'),
        ('R1 index_to_one_hot(bool)', lambda: jets.index_to_one_hot((True, 0, 1), SHAPE), 'ValueError',
         r'^index_to_one_hot: index\[0\] must be an integer array; got dtype bool$'),
        ('R1 ambient(bool)', lambda: be.t3_entries_ambient_transpose((True, 0, 1), SHAPE, np.ones(())),
         'ValueError', r'^t3_entries_ambient_transpose: index\[0\] must be an integer array; got dtype bool$'),
        ('R2 t3_entries((7,),(1,),(7,))', lambda: be.t3_entries(x.data, (IDX[0], IDX[1][:1], IDX[2])), 'ValueError',
         r'^sampling_variables: index\[1\] has shape \(1,\), where index\[0\] has \(7,\): the d arrays of an index '
         r'have one shape W, exactly \(they are not broadcast\)$'),
        ('R2 corewise_transpose((1,),(7,),(7,))', lambda: be.t3_entries_corewise_transpose(
            x.data, (IDX[0][:1], IDX[1], IDX[2]), c7), 'ValueError',
         r'^sampling_variables: index\[1\] has shape \(7,\), where index\[0\] has \(1,\)'),
        ('R2 batch _W', lambda: bfit.LeastSquaresBatch('entries', (), (IDX[0], IDX[1][:1], IDX[2])).n_measurements,
         'ValueError', r'^LeastSquaresBatch: index\[1\] has shape \(1,\)'),
        ('R3 t3_entries(uneven list)', lambda: be.t3_entries(x.data, ([0, 1], [[1], [2, 3]], [2, 3])), 'ValueError',
         r'^sampling_variables: index\[1\] is neither an integer array nor an integer or a \(nested\) list of '
         r'integers of one shape: numpy cannot read it as one array$'),
        ('R3 dense_entries(uneven list)', lambda: be.dense_entries(T, ([0, 1], [[1], [2, 3]], [2, 3])), 'ValueError',
         r'^dense_entries: index\[1\] is neither an integer array nor an integer or a \(nested\) list'),
        ('R3 index_to_one_hot(uneven list)', lambda: jets.index_to_one_hot(([0, 1], [[1], [2, 3]], [2, 3]), SHAPE),
         'ValueError', r'^index_to_one_hot: index\[1\] is neither an integer array nor an integer'),
        ('R3 ambient(uneven list)', lambda: be.t3_entries_ambient_transpose(([0, 1], [[1], [2, 3]], [2, 3]), SHAPE,
                                                                            np.ones(2)), 'ValueError',
         r'^t3_entries_ambient_transpose: index\[1\] is neither an integer array nor an integer'),
        ('R3 batch(uneven list)', lambda: bfit.LeastSquaresBatch('entries', (), ([0, 1], [[1], [2, 3]], [2, 3]))
         .n_measurements, 'ValueError', r'^LeastSquaresBatch: index\[1\] is neither an integer array nor an integer'),
        ('R3 tv_entries_transpose(uneven list)', lambda: be.tv_entries_transpose(F4, ([0, 1], [[1], [2, 3]], [2, 3]),
                                                                                  np.ones(2)), 'ValueError',
         r'^sampling_variables: index\[1\] is neither an integer array nor an integer'),
        ('L1 t3_probe(ux)', lambda: bp.t3_probe(ux.data, ww), 'TypeError',
         r"^t3_probe is the ragged layer's function: its point or frame is tuples of cores \(a TuckerTensorTrain's "
         r"\.data, a T3Frame's\); got a uniform one \(supercores\); for a uniform object call ut3_sampling\.ut3_probe$"),
        ('A1 index_to_one_hot(array)', lambda: jets.index_to_one_hot(rows, SHAPE), 'TypeError',
         r"^index_to_one_hot: the index is a tuple or a list of d integer arrays, each of shape W \(numpy's "
         r"multi-index\); for one array of shape \(d,\)\+W, pass tuple\(index\); got one array \(packed\)$"),
        ('A1 dense_entries(array)', lambda: be.dense_entries(T, rows), 'TypeError', r'^dense_entries: the index is a '),
        ('A1 ambient(array)', lambda: be.t3_entries_ambient_transpose(rows, SHAPE, c7), 'TypeError',
         r'^t3_entries_ambient_transpose: the index is a '),
        ('A1 reference(array)', lambda: sdef.z('entries', F4, rows, None, ()), 'TypeError', r'the index is a tuple'),
        ('A2 ba.t3_apply_ambient_transpose(packed)', lambda: ba.t3_apply_ambient_transpose(packed_ww, c7),
         'TypeError', r'^t3_apply_ambient_transpose: the input jets ww are a tuple or a list of d arrays, one per '
                      r'mode; for one packed array use packing\.unpack_vectors\(packed, mode_sizes\); got one array '
                      r'\(packed\)$'),
        ('A2 dense_probe(packed)', lambda: bp.dense_probe(T, packed_ww, ()), 'TypeError', r'^dense_probe: the input '),
        ('A2 reference probe(packed)', lambda: sdef.z('probe', F4, packed_ww, None, ()), 'TypeError',
         r'the input jets ww are a tuple or a list'),
        ('A3 probe ambient c packed', lambda: bp.t3_probe_ambient_transpose(ww, np.zeros((3, 7, 6))), 'TypeError',
         r'^t3_probe_ambient_transpose: c is a tuple or a list of d arrays'),
        ('A4 index_to_one_hot(2 members)', lambda: jets.index_to_one_hot(IDX[:2], SHAPE), 'ValueError',
         r'^index_to_one_hot: the index has one member per mode, len\(shape\) = 3; got 2$'),
        ('D1 reference stacked frame', lambda: sdef.z('entries', tuple(tuple(np.stack([c, c]) for c in s) for s in F4),
                                                       IDX, None, ()), 'ValueError',
         r'^the dense reference has no stack C \(D\[0\] has shape \(2, 2, 4\)\): apply it to each element of the stack$'),
        ('D2 reference bool', lambda: sdef.z('entries', F4, (True, 0, 1), None, ()), 'ValueError',
         r'^the dense reference: index\[0\] is an integer array \(not bool\); got dtype bool$'),
        ('D2 reference two shapes', lambda: sdef.z('entries', F4, (IDX[0], IDX[1][:1], IDX[2]), None, ()),
         'ValueError', r'^the dense reference: index\[1\] has shape \(1,\), where index\[0\] has \(7,\): one shape W, '
                       r'not broadcast$'),
        ('K1 oracle sums mode-leading y', lambda: bfit.LeastSquaresOracle().query(
            F4, bfit.LeastSquaresBatch('probe', (), ww, np.zeros((3, 7, 6))), ('y_block_sumsq',)), 'TypeError',
         r'of the probe kind is a tuple or a list of d arrays, one per mode \(the ragged form\); for one packed array '
         r'use packing\.unpack_vectors\(packed, mode_sizes\); got one array \(packed\)$'),
        ('K2 oracle sums apply y as a tuple', lambda: bfit.LeastSquaresOracle().query(
            F4, bfit.LeastSquaresBatch('apply', (), ww, (np.zeros(7),)), ('y_block_sumsq',)), 'TypeError',
         r'^the data y of the apply kind is one array, of the type of z; got a tuple of length 1$'),
        ('K2 oracle sums entries full weight as a list', lambda: bfit.LeastSquaresOracle().query(
            F4, bfit.LeastSquaresBatch('entries', (), IDX, np.zeros(7), full_weight=[np.ones(7)]),
            ('y_block_sumsq',)), 'TypeError',
         r'^the full weight of the entries kind is one array, of the type of z; got a list of length 1$'),
        ('E4 engine probe full weight packed', lambda: sv.sampling_variables(
            'probe', F4, ww, ('f',), y=y_probe, full_weight=np.ones((3, 7, 6))), 'TypeError',
         r'^sampling_variables: on a ragged frame the full weight of the probe kind is a tuple or a list of d arrays, '
         r'one per mode; for one packed array use packing\.unpack_vectors\(packed, mode_sizes\); got one array '
         r'\(packed\)$'),
        ('E4b engine entries full weight list', lambda: sv.sampling_variables(
            'entries', F4, IDX, ('f',), y=np.zeros(7), full_weight=[np.ones(7)]), 'TypeError',
         r'^sampling_variables: the full weight of the entries kind is one array, of the type of z; got a list'),
        ('A5 dense_entries()', lambda: be.dense_entries(T, ()), 'ValueError',
         r'^dense_entries: the index has one member per mode, 1 <= d <= T\.ndim = 3; got 0$'),
        ('A5 dense_entries(d+1)', lambda: be.dense_entries(T, IDX + (IDX[0],)), 'ValueError',
         r'^dense_entries: the index has one member per mode, 1 <= d <= T\.ndim = 3; got 4$'),
        ('A6 ambient(d-1)', lambda: be.t3_entries_ambient_transpose(IDX[:2], SHAPE, c7), 'ValueError',
         r'^t3_entries_ambient_transpose: the index has one member per mode, len\(shape\) = 3; got 2$'),
        ('A6 ambient(d+1)', lambda: be.t3_entries_ambient_transpose(IDX + (IDX[0],), SHAPE, c7), 'ValueError',
         r'^t3_entries_ambient_transpose: the index has one member per mode, len\(shape\) = 3; got 4$'),
        ('A4 index_to_one_hot(empty)', lambda: jets.index_to_one_hot([], SHAPE), 'ValueError',
         r'^index_to_one_hot: the index has one member per mode, len\(shape\) = 3; got 0$'),
        ('E3 t3_entries(empty list)', lambda: be.t3_entries(x.data, []), 'ValueError',
         r'^sampling_variables: the entries index has one member per mode, d = 3; got 0$'),
        ('D3 reference(d-1)', lambda: sdef.z('entries', F4, IDX[:2], None, ()), 'ValueError',
         r'^the dense reference: the index has one member per mode, d = 3; got 2$'),
        ('D2b reference uneven member', lambda: sdef.z('entries', F4, ([0, 1], [[1], [2, 3]], [2, 3]), None, ()),
         'ValueError', r'^the dense reference: index\[1\] is not one array of integers \(numpy cannot read it\)$'),
        ('R0 batch n_measurements()', lambda: bfit.LeastSquaresBatch('entries', (), ()).n_measurements, 'ValueError',
         r'^LeastSquaresBatch: the index has no member: one integer array per mode, d >= 1$'),
        ('R0 batch take([])', lambda: bfit.LeastSquaresBatch('entries', (), []).take(np.arange(1)), 'ValueError',
         r'^LeastSquaresBatch: the index has no member: one integer array per mode, d >= 1$'),
        ('B0 batch sample None', lambda: bfit.LeastSquaresBatch('entries', (), None).n_measurements, 'TypeError',
         r'^LeastSquaresBatch: the sample is a tuple or a list of d arrays \(ragged\) or one array whose first axis '
         r'is the mode \(packed\); got a NoneType$'),
        ('B0 batch sample dict (probe)', lambda: bfit.LeastSquaresBatch('probe', (), {}).take(np.arange(1)),
         'TypeError', r'^LeastSquaresBatch: the sample is a tuple or a list of d arrays \(ragged\) or one array '
                      r'whose first axis is the mode \(packed\); got a dict$'),
        ('B0 batch sample generator (apply)', lambda: bfit.LeastSquaresBatch('apply', (), (w for w in ww))
         .n_measurements, 'TypeError', r'^LeastSquaresBatch: the sample is .*; got a generator$'),
        ('R1u ut3_entries(bool packed)', lambda: ut3s.ut3_entries(ux.data, rows > 1), 'ValueError',
         r'^sampling_variables: the entries index must be an integer array; got dtype bool$'),
        ('R1u ut3_entries(float packed)', lambda: ut3s.ut3_entries(ux.data, rows * 1.0), 'ValueError',
         r'^sampling_variables: the entries index must be an integer array; got dtype float64$'),
        ('R1u utv_entries(bool packed)', lambda: utvs.utv_entries(UF, uvar, rows > 1), 'ValueError',
         r'^sampling_variables: the entries index must be an integer array; got dtype bool$'),
        ('R1u uniform fit, bool packed index', lambda: bfit.LeastSquaresOracle().query(
            ux.data, bfit.LeastSquaresBatch('entries', (), rows > 1, np.zeros(7)), ('f',)), 'ValueError',
         r'^sampling_variables: the entries index must be an integer array; got dtype bool$'),
        ('R1 pack_index(bool member)', lambda: ufit.pack_batch(bfit.LeastSquaresBatch('entries', (), (True, 0, 1))),
         'ValueError', r'^pack_index: index\[0\] must be an integer array; got dtype bool$'),
        ('A7 reference probe y one array', lambda: sdef.r('probe', F4, ww, None, (), y=np.zeros((3, 7, 6))), 'TypeError',
         r'^the dense reference: the data y of the probe kind is a tuple or a list of d arrays, one per mode; for one '
         r'packed array use packing\.unpack_vectors\(packed, mode_sizes\); got one array$'),
        ('A8 reference apply y tuple', lambda: sdef.r('apply', F4, ww, None, (), y=(np.zeros(7),)), 'TypeError',
         r'^the dense reference: the data y of the apply kind is one array, got a tuple$'),
        ('A8 reference entries y list', lambda: sdef.r('entries', F4, IDX, None, (), y=[np.zeros(7)]), 'TypeError',
         r'^the dense reference: the data y of the entries kind is one array, got a list$'),
        ('C1 check_vectors form before shape', lambda: packing.check_vectors(packed_ww, (), None), 'TypeError',
         r'^vectors must be a tuple or a list of d arrays'),
        ('C2 check_probe_full_weight packed', lambda: packing.check_probe_full_weight(
            np.ones((3, 7, 6)), ww, ()), 'TypeError',
         r'; for one packed array use packing\.unpack_vectors\(packed, mode_sizes\); got one array \(packed\)$'),
        ('empty index t3_entries()', lambda: be.t3_entries(x.data, ()), 'ValueError', r''),
        ('empty index dense_entries()', lambda: be.dense_entries(T, ()), 'ValueError', r''),
        ('empty index index_to_one_hot()', lambda: jets.index_to_one_hot((), SHAPE), 'ValueError', r''),
        ('empty index ambient()', lambda: be.t3_entries_ambient_transpose((), SHAPE, np.ones(())), 'ValueError', r''),
    ]
    for label, f, exc, regex in A_ROWS:
        got, msg = outcome(f)
        check(got == exc and re.search(regex, msg) is not None, 'A %s' % label,
              '-> %s: %s' % (got, msg[:230] if got != 'ACCEPT' else ''))

# ------------------------------------------------------------------------------------------------------------- B
if 'B' in SECTIONS:
    print('== B: the member rule on every backend path')
    i0, i1, i2 = IDX
    CASES = [
        ('tuple of arrays', IDX, 'ok'), ('list of arrays', list(IDX), 'ok'), ('ints', (1, 0, 5), 'ok'),
        ('nested lists', tuple(m.tolist() for m in IDX), 'ok'), ('numpy ints', (np.int32(1), np.int64(0), 5), 'ok'),
        ('negative', (i0 - 4, i1, i2 - 6), 'ok'), ('W = (0,)', (i0[:0], i1[:0], i2[:0]), 'ok'),
        ('two shapes (7,),(1,),(7,)', (i0, i1[:1], i2), 'ValueError'),
        ('two shapes (1,),(7,),(7,)', (i0[:1], i1, i2), 'ValueError'),
        ('int beside arrays', (1, i1, i2), 'ValueError'),
        ('Python bool', (True, 0, 1), 'ValueError'), ('numpy bool', (np.bool_(True), 0, 1), 'ValueError'),
        ('bool array', (i0 > 1, i1, i2), 'ValueError'), ('float array', (i0 * 1.0, i1, i2), 'ValueError'),
        ('string', ('a', 0, 1), 'ValueError'), ('None member', (None, 0, 1), 'ValueError'),
        ('slice', (slice(None), 0, 1), 'ValueError'), ('Ellipsis', (Ellipsis, 0, 1), 'ValueError'),
        ('empty tuple', (), 'ValueError'), ('empty list', [], 'ValueError'), ('d-1', IDX[:2], 'ValueError'),
        ('d+1', IDX + (i0,), 'ValueError'), ('one (d,)+W array', np.stack(IDX), 'TypeError'),
        ('0-d array', np.array(3), 'TypeError'), ('generator', (m for m in IDX), 'TypeError'),
    ]
    if JAX:
        import jax.numpy as jnp
        CASES += [('jax members', tuple(jnp.asarray(m) for m in IDX), 'ok'),
                  ('one jax array', jnp.asarray(np.stack(IDX)), 'TypeError')]

    def dense_of(idx):
        a = [np.asarray(m) for m in idx]
        return T[tuple(a)]

    def adjoint_of(c):                                              # <x.entries(idx), c> = <T, scatter> check
        return c

    PATHS = [
        ('x.entries', lambda idx: x.entries(idx), 'forward'),
        ('t3_entries', lambda idx: be.t3_entries(x.data, idx), 'forward'),
        ('tv_entries', lambda idx: be.tv_entries(F4, var.data, idx), 'tangent'),
        ('engine', lambda idx: sv.sampling_variables('entries', F4, idx, ('z',))[0], 'forward'),
        ('dense_entries', lambda idx: be.dense_entries(T, idx), 'forward'),
        ('reference z', lambda idx: sdef.z('entries', F4, idx, None, ()), 'forward'),
        ('index_to_one_hot', lambda idx: jets.index_to_one_hot(idx, SHAPE), 'one_hot'),
        ('corewise_tangent', lambda idx: be.t3_entries_corewise_tangent(x.data, idx, core_dirs), 'tangent'),
        ('corewise_transpose', lambda idx: be.t3_entries_corewise_transpose(x.data, idx, np.ones(np.shape(
            np.asarray(idx[0] if isinstance(idx, (tuple, list)) and len(idx) else 0)))), 'adjoint'),
        ('corewise_hessian', lambda idx: be.t3_entries_corewise_hessian(x.data, idx, np.ones(np.shape(
            np.asarray(idx[0] if isinstance(idx, (tuple, list)) and len(idx) else 0))), core_dirs), 'adjoint'),
        ('tv_entries_transpose', lambda idx: be.tv_entries_transpose(F4, idx, np.ones(np.shape(
            np.asarray(idx[0] if isinstance(idx, (tuple, list)) and len(idx) else 0)))), 'adjoint'),
        ('ambient_transpose', lambda idx: be.t3_entries_ambient_transpose(idx, SHAPE, np.ones(np.shape(
            np.asarray(idx[0] if isinstance(idx, (tuple, list)) and len(idx) else 0)))), 'adjoint'),
        ('check_index', lambda idx: packing.check_index(idx, SHAPE), 'checker'),
        ('batch.check', lambda idx: bfit.LeastSquaresBatch('entries', (), idx).check(SHAPE), 'checker'),
        ('batch.n_measurements', lambda idx: bfit.LeastSquaresBatch('entries', (), idx).n_measurements, 'reader'),
        ('pack_index', lambda idx: packing.pack_index(idx), 'packer'),
    ]
    verdicts = {}
    for cname, idx, owed in CASES:
        row = {}
        for pname, f, role in PATHS:
            if pname in ('check_index', 'pack_index') and packing is None:
                continue
            idx_now = (m for m in IDX) if cname == 'generator' else idx
            got, val = outcome(lambda: f(idx_now))
            row[pname] = got
            if got == 'ACCEPT' and role == 'forward' and not (pname == 'dense_entries' and cname == 'd-1'):
                try:
                    want = dense_of(idx)
                    check(np.allclose(np.asarray(val), want) and np.shape(val) == np.shape(want),
                          'B value %s / %s' % (pname, cname), '%s vs %s' % (np.shape(val), np.shape(want)))
                except Exception as e:                              # noqa: BLE001
                    check(False, 'B value %s / %s' % (pname, cname), repr(e)[:100])
        verdicts[cname] = row
        want_cls = 'ACCEPT' if owed == 'ok' else owed
        bad = {p: g for p, g in row.items() if g != want_cls and not (pname == 'pack_index' and owed == 'TypeError')}
        if cname in ('empty tuple', 'empty list', 'd-1', 'd+1'):        # the packer and the batch know no d (R0)
            bad = {p: g for p, g in bad.items() if not (p in ('pack_index', 'batch.n_measurements')
                                                        and cname in ('d-1', 'd+1'))}
            if cname == 'd-1':                                          # dense_entries: T's first axis a stack (D21)
                bad.pop('dense_entries', None)
        check(not bad, 'B rule %-28s owed %-10s' % (cname, want_cls), bad)
    print('   matrix (path x case):')
    names = [p for p, _, _ in PATHS if any(p in r for r in verdicts.values())]
    for cname, row in verdicts.items():
        print('   %-28s %s' % (cname, ' '.join('%s' % {'ACCEPT': '.', 'ValueError': 'V', 'TypeError': 'T',
                                                        'IndexError': 'I'}.get(row.get(p), '?') for p in names)))
    print('   columns:', ', '.join(names))
    if JAX:
        import jax
        import jax.numpy as jnp
        xj = t3.TuckerTensorTrain(*jax.tree_util.tree_map(jnp.asarray, x.data))
        lists = [[0, 1], [1, 2], [2, 3]]
        want = T[tuple(np.asarray(m) for m in lists)]
        for label, f in (('jit x.entries(list of lists)', lambda: jax.jit(lambda a, i: a.entries(i))(xj, lists)),
                         ('jit t3_entries(list of lists)', lambda: jax.jit(be.t3_entries)(xj.data, lists)),
                         ('jit batch n and take', lambda: jax.jit(lambda b: b.take(jnp.arange(2)).sample)(
                             bfit.LeastSquaresBatch('entries', (), lists)))):
            got, val = outcome(f)
            ok = got == 'ACCEPT'
            if ok and 'take' not in label:
                ok = np.allclose(np.asarray(val), want, atol=1e-5)
            check(ok, 'B %s' % label, '%s %s' % (got, str(val)[:150] if got != 'ACCEPT' else ''))

# ------------------------------------------------------------------------------------------------------------- C
if 'C' in SECTIONS:
    print("== C: the batch's readers on both forms")
    rng = np.random.default_rng(1)
    for W in ((), (4,), (2, 3)):
        members = tuple(rng.integers(0, n, size=W) for n in SHAPE)
        y = T[members]
        forms = [('tuple of arrays', members), ('list of lists', [np.asarray(m).tolist() for m in members])]
        if W == ():
            forms.append(('tuple of ints', tuple(int(m) for m in members)))
        n = int(np.prod(W)) if W else 1
        draws = np.array([n - 1, 0]) if n > 1 else np.array([0])
        for fname, idx in forms:
            ragged = bfit.LeastSquaresBatch('entries', (), idx, y)
            got, packed = outcome(lambda: ufit.pack_batch(ragged))
            check(got == 'ACCEPT' and hasattr(packed.sample, 'shape') and np.array_equal(packed.sample,
                                                                                        np.stack(members)),
                  'C pack_batch(%s, W=%s) is np.stack' % (fname, W), got)
            for label, batch in (('ragged', ragged), ('packed', packed if got == 'ACCEPT' else None)):
                if batch is None:
                    continue
                got_n, nm = outcome(lambda: batch.n_measurements)
                check(got_n == 'ACCEPT' and nm == n, 'C n_measurements %s %s W=%s' % (label, fname, W),
                      '%s %s' % (got_n, nm))
                got_t, sub = outcome(lambda: batch.take(draws))
                if got_t != 'ACCEPT':
                    check(False, 'C take %s %s W=%s' % (label, fname, W), sub[:150])
                    continue
                want = tuple(np.asarray(m).reshape(-1)[draws] for m in members)
                s = sub.sample
                if label == 'ragged':
                    ok = isinstance(s, tuple) and all(np.array_equal(a, b) for a, b in zip(s, want))
                else:
                    ok = hasattr(s, 'shape') and np.array_equal(s, np.stack(want))
                check(ok, 'C take %s %s W=%s (form and values)' % (label, fname, W), type(s).__name__)
                check(np.array_equal(sub.y, np.asarray(y).reshape(-1)[draws]) and sub.minibatch_scale == n / len(draws),
                      'C take y and scale %s %s W=%s' % (label, fname, W))
        if got == 'ACCEPT':
            import t3toolbox.backend.optimizers as bopt
            sig = inspect.signature(bopt.flat_draw)
            got_d, draw = outcome(lambda: bopt.flat_draw(packed, 2) if len(sig.parameters) == 2
                                  else bopt.flat_draw(None, packed, 2))
            if got_d == 'ACCEPT':
                fn = draw if callable(draw) else None
                got_s, sub = outcome(lambda: fn(np.random.default_rng(3)))
                ok = got_s == 'ACCEPT' and hasattr(sub.sample, 'shape') and np.array_equal(
                    sub.sample, np.stack([np.asarray(m).reshape(-1)[np.asarray(sub.drawn_indices)] for m in members]))
                check(ok, 'C flat_draw on the packed batch W=%s gathers samples, not modes' % (W,), got_s)
            else:
                check(False, 'C flat_draw W=%s' % (W,), draw[:150])

# ------------------------------------------------------------------------------------------------------------- D
if 'D' in SECTIONS:
    print('== D: the ragged faces refuse a uniform object, naming the twin')
    uframe = ux.orthogonal_representations()[0].data if hasattr(ux, 'orthogonal_representations') else None
    if uframe is None:
        import t3toolbox.uniform_frame_variations_format as ubv
        uframe = ubv.ut3_orthogonal_representations(ux)[0].data
    faces = []
    for mod in (bp, ba, be):
        for name in mod.__all__:
            if (name.startswith('t3_') or name.startswith('tv_')) and 'ambient' not in name:
                faces.append((mod, name))
    check(len(faces) == 18, 'D 18 faces found', len(faces))
    for mod, name in faces:
        f = getattr(mod, name)
        params = [p for p in inspect.signature(f).parameters.values() if p.default is p.empty]
        obj = uframe if name.startswith('tv_') else ux.data
        twin_mod = 'utv_sampling' if name.startswith('tv_') else 'ut3_sampling'
        twin = 'u' + name
        check(hasattr(utvs if name.startswith('tv_') else ut3s, twin), 'D %s has the twin %s.%s' % (name, twin_mod,
                                                                                                    twin))
        got, msg = outcome(lambda: f(obj, *([None] * (len(params) - 1))))
        check(got == 'TypeError' and ('%s.%s' % (twin_mod, twin)) in msg and msg.startswith(name + ' '),
              'D %s(uniform, None...) -> TypeError naming %s.%s' % (name, twin_mod, twin), '%s: %s' % (got, msg[:120]))

# ------------------------------------------------------------------------------------------------------------- E
if 'E' in SECTIONS:
    print('== E (printed, never failing): a bool beside integers, on each layer')
    for label, idx in (('(True, 0, 1)', (True, 0, 1)), ('(np.True_, 0, 1)', (np.True_, 0, 1)),
                       ('([True, False], [0, 1], [1, 2])', ([True, False], [0, 1], [1, 2]))):
        for path, f in (('x.entries', lambda: x.entries(idx)), ('t3_entries', lambda: be.t3_entries(x.data, idx)),
                        ('ux.entries', lambda: ux.entries(idx)),
                        ('ut3_entries', lambda: ut3s.ut3_entries(ux.data, idx)),
                        ('pack_batch', lambda: ufit.pack_batch(bfit.LeastSquaresBatch('entries', (), idx)))):
            got, val = outcome(f)
            print('   %-34s %-12s %s' % (label, path, got if got != 'ACCEPT' else 'ACCEPT (the bool read as 1)'
                                         if path.endswith('entries') else 'ACCEPT'))

print('checks: %d ok, %d failed' % (N_OK[0], len(FAIL)))
print('RESULT:', 'PASS' if not FAIL else 'FAIL')
sys.exit(1 if FAIL else 0)
