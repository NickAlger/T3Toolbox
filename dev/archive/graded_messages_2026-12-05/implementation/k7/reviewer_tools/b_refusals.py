"""K7 build reviewer (Claude), 2026-12-05: part D bar 2, every refusal against `k7/prose_edits.md` §0, word for word,
through every route, each named fix run to its end, and under jax.jit where the function can be traced.

    PYTHONPATH=<tree> python -B b_refusals.py > OUT.txt       (run on the built tree; on the base tree it shows today)

Each line: ROW  ROUTE  RESULT, where RESULT is 'OK' (the exception type and the WHOLE message equal to the table's),
'FIX OK' (the named fix run: no second refusal, the value as stated), or what differs. The expected words are written
here from the prose table, not read from the library.
"""
import dataclasses
import warnings

import numpy as np

warnings.filterwarnings('ignore')
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import t3toolbox.tucker_tensor_train as t3  # noqa: E402
import t3toolbox.manifold as t3m  # noqa: E402
import t3toolbox.uniform_tucker_tensor_train as ut3  # noqa: E402
import t3toolbox.uniform_frame_variations_format as ufvf  # noqa: E402
import t3toolbox.fitting as fitting  # noqa: E402
import t3toolbox.backend.packing as packing  # noqa: E402
import t3toolbox.backend.sampling_variables as sv  # noqa: E402
import t3toolbox.backend.ut3_sampling as ut3s  # noqa: E402
import t3toolbox.backend.utv_sampling as utvs  # noqa: E402
import t3toolbox.backend.probing as probing  # noqa: E402
import t3toolbox.backend.apply as apply_  # noqa: E402
import t3toolbox.backend.geometry as bgeo  # noqa: E402
import t3toolbox.backend.data_preparation as prep  # noqa: E402
import t3toolbox.backend.jets as jets  # noqa: E402
import t3toolbox.backend.ufv_conversions as ufvc  # noqa: E402
import t3toolbox.backend.ut3_conversions as ut3c  # noqa: E402
from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch  # noqa: E402

np.random.seed(0)
SHAPE = (4, 5, 3)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
frame = t3m.MANIFOLD.frame(x)
uf = ufvf.UT3Frame.from_t3frame(frame, N=7, nD=4, nU=4, rL=4, rR=4).data
ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4).data
rng = np.random.default_rng(0)
ww = [rng.standard_normal((6, n)) for n in SHAPE]
yy = [rng.standard_normal((6, n)) for n in SHAPE]
pww, pyy = packing.pack_vectors(ww, N=7), packing.pack_vectors(yy, N=7)
scales = [0.5 + rng.random(n) for n in SHAPE]
y_apply = rng.standard_normal(6)
PV = ut3.PackedVectors.pack(ww, N=7)


def run(f):
    try:
        return 'RUNS', f()
    except Exception as e:                                           # noqa: BLE001
        return type(e).__name__, str(e)


def check(row, route, f, etype, words):
    kind, out = run(f)
    if kind == etype.__name__ and out == words:
        print('%s\t%s\tOK' % (row, route))
    else:
        print('%s\t%s\tDIFFERS: got %s: %s\n\t\twant %s: %s' % (row, route, kind, str(out)[:300], etype.__name__,
                                                                words))


def fixed(row, route, f, ref=None, tol=None):
    kind, out = run(f)
    if kind != 'RUNS':
        print('%s\t%s\tFIX REFUSED: %s: %s' % (row, route, kind, out[:200]))
        return
    if ref is None:
        print('%s\t%s\tFIX OK (runs)' % (row, route))
        return
    a, b = flat(out), flat(ref)
    if tol is None:
        good = len(a) == len(b) and all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(a, b))
    else:
        good = len(a) == len(b) and all(np.allclose(np.asarray(p), np.asarray(q), rtol=tol, atol=tol)
                                        for p, q in zip(a, b))
    print('%s\t%s\t%s' % (row, route, 'FIX OK (%s)' % ('bitwise' if tol is None else 'within %g' % tol) if good
                          else 'FIX VALUE DIFFERS'))


def flat(v):
    if isinstance(v, (tuple, list)):
        return [leaf for item in v for leaf in flat(item)]
    if hasattr(v, 'array'):
        return [v.array]
    return [v]


def given(v):
    return packing._given(v)


# ------------------------------------------------------------------ F1 to F4: a store in the other container
def F_words(uniform, manifold, S, g):
    if uniform:
        return ("sampling_variables: a uniform %s are supercores, one array each (its layout is read off the first, %s);"
                " got %s as %s; stack padded slices with np.stack(%s), and convert a ragged %s whole with %s"
                % ("frame's stores" if manifold else "point's cores", 'D' if manifold else 'B', S, g, S,
                   'frame' if manifold else 'point',
                   'ufv_conversions.t3frame_to_ut3frame' if manifold else 'ut3_conversions.t3_to_ut3'))
    return ("sampling_variables: a ragged %s are tuples or lists of d cores (its layout is read off the first, %s); got"
            " %s as %s; for d cores of one shape pass tuple(%s), and convert a uniform %s whole with %s"
            % ("frame's stores" if manifold else "point's cores", 'D' if manifold else 'B', S, g, S,
               'frame' if manifold else 'point',
               'ufv_conversions.ut3frame_to_t3frame' if manifold else 'ut3_conversions.ut3_to_t3'))


def readers(fr, uniform, manifold):
    sample = pww if uniform else ww
    out = {'engine z': lambda: sv.sampling_variables('probe', fr, sample, ('z',)),
           'frame_shape': lambda: sv.frame_shape(fr), 'frame_stack_shape': lambda: sv.frame_stack_shape(fr),
           'frame_padded_width': lambda: sv.frame_padded_width(fr),
           'oracle f': lambda: LeastSquaresOracle().query(fr, LeastSquaresBatch('probe', (), sample,
                                                                                pyy if uniform else tuple(yy)), ('f',)),
           'oracle y_block_sumsq': lambda: LeastSquaresOracle().query(
               fr, LeastSquaresBatch('probe', (), sample, pyy if uniform else tuple(yy)), ('y_block_sumsq',)),
           'frontend _frontend_frame': lambda: fitting._frontend_frame(fr)}
    if manifold:
        out['twin probe'] = (lambda: utvs.utv_probe_transpose(fr, pww, pyy)) if uniform else \
            (lambda: probing.tv_probe_transpose(fr, ww, tuple(yy)))
        out['geometry _require_frame_form'] = lambda: bgeo._require_frame_form(
            fr, ('uniform' if uniform else 'ragged', 'manifold'), 'base_point')
    else:
        out['twin probe'] = (lambda: ut3s.ut3_probe(fr, pww)) if uniform else (lambda: probing.t3_probe(fr, ww))
        out['geometry _require_frame_form'] = lambda: bgeo._require_frame_form(
            fr, ('uniform' if uniform else 'ragged', 'corewise'), 'base_point')
    return out


def store_rows():
    U = frame.data[1]
    stores = {'U': 1, 'L': 2, 'R': 3}
    for S, i in stores.items():                                  # F1: each store of a uniform frame
        for label, bad in (('list of padded slices', list(uf[i])), ('tuple of padded slices', tuple(uf[i])),
                           ('list of ragged cores', list(frame.data[i])), ('a PackedVectors', PV), ('None', None)):
            fr = uf[:i] + (bad,) + uf[i + 1:]
            for route, f in readers(fr, True, True).items():
                check('F1 %s %s' % (S, label), route, f, TypeError, F_words(True, True, S, given(bad)))
        fixed('F1 %s' % S, 'np.stack(slices), engine z', lambda: sv.sampling_variables(
            'probe', uf[:i] + (np.stack(list(uf[i])),) + uf[i + 1:], pww, ('z',)),
            sv.sampling_variables('probe', uf, pww, ('z',)))
    fixed('F1', 'ufv_conversions.t3frame_to_ut3frame(ragged), engine z per element', lambda: packing.unpack_vectors(
        sv.sampling_variables('probe', ufvc.t3frame_to_ut3frame(frame.data), packing.pack_vectors(
            ww, N=max(SHAPE)), ('z',))[0], SHAPE), sv.sampling_variables('probe', frame.data, ww, ('z',))[0], 1e-12)
    for label, bad in (('tuple of padded slices', tuple(ux[1])), ('list of ragged cores', list(x.data[1]))):
        fr = (ux[0], bad) + ux[2:]
        for route, f in readers(fr, True, False).items():
            check('F2 G %s' % label, route, f, TypeError, F_words(True, False, 'G', given(bad)))
    fixed('F2', 'np.stack(G), engine z', lambda: sv.sampling_variables('probe', (ux[0], np.stack(tuple(ux[1])))
                                                                        + ux[2:], pww, ('z',)),
          sv.sampling_variables('probe', ux, pww, ('z',)))
    fixed('F2', 'ut3_conversions.t3_to_ut3(ragged point), ut3_probe per element', lambda: packing.unpack_vectors(
        ut3s.ut3_probe(ut3c.t3_to_ut3(x.data), packing.pack_vectors(ww, N=max(SHAPE))), SHAPE),
        probing.t3_probe(x.data, ww), 1e-12)
    for S, i in stores.items():                                  # F3: each store of a ragged frame
        for label, bad in (('one padded supercore', uf[i]), ('a PackedVectors', PV), ('None', None)):
            fr = frame.data[:i] + (bad,) + frame.data[i + 1:]
            for route, f in readers(fr, False, True).items():
                check('F3 %s %s' % (S, label), route, f, TypeError, F_words(False, True, S, given(bad)))
    tight = t3m.MANIFOLD.frame(t3.TuckerTensorTrain.randn((4, 4, 4), (2, 2, 2), (1, 2, 2, 1)))
    Ut = tight.data[1]
    if len({np.shape(c) for c in Ut}) == 1:
        www = [w[:, :4] for w in ww]
        bad = np.stack(Ut)
        check('F3 U one array of equal cores', 'engine z', lambda: sv.sampling_variables(
            'probe', (tight.data[0], bad) + tight.data[2:], www, ('z',)), TypeError,
            F_words(False, True, 'U', given(bad)))
        fixed('F3', 'tuple(U), engine z', lambda: sv.sampling_variables(
            'probe', (tight.data[0], tuple(bad)) + tight.data[2:], www, ('z',)),
            sv.sampling_variables('probe', tight.data, www, ('z',)))
    fixed('F3', 'ufv_conversions.ut3frame_to_t3frame(uniform), engine z', lambda: sv.sampling_variables(
        'probe', ufvc.ut3frame_to_t3frame(uf), ww, ('z',)), sv.sampling_variables('probe', frame.data, ww, ('z',)),
        1e-12)
    for label, bad in (('one supercore', ux[1]), ('a PackedVectors', PV)):
        fr = (x.data[0], bad)
        for route, f in readers(fr, False, False).items():
            check('F4 G %s' % label, route, f, TypeError, F_words(False, False, 'G', given(bad)))
    fixed('F4', 'ut3_conversions.ut3_to_t3(uniform point), t3_probe', lambda: probing.t3_probe(
        ut3c.ut3_to_t3(ux), ww), probing.t3_probe(x.data, ww), 1e-12)
    # jax arrays and tracers as stores read as one array
    jf = tuple(jnp.asarray(a) for a in uf[:4]) + uf[4:]
    fixed('F jax', 'frame_form of jax stores', lambda: sv.frame_form(jf))
    fixed('F jax', 'engine under jit, the four stores traced', lambda: jax.jit(
        lambda *s: sv.sampling_variables('probe', s + uf[4:], jnp.asarray(pww), ('z',))[0])(*uf[:4]))
    fixed('F jax', 'frame_stack_shape under jit, stores traced', lambda: jax.jit(
        lambda *s: (sv.frame_stack_shape(s + uf[4:]), s[0])[1])(*uf[:4]))
    fixed('F jax', 'ragged engine under jit, cores traced', lambda: jax.jit(
        lambda D, U, L, R: sv.sampling_variables('probe', (D, U, L, R), tuple(jnp.asarray(w) for w in ww), ('z',))[0]
    )(*frame.data))


# ------------------------------------------------------------------ F5, F5b, F5c and F6: a sample's members
MEMBERS = {'None': None, 'str': 'abc', 'list': ww[1].tolist(), 'tuple': tuple(map(tuple, ww[1].tolist())),
           'dict': {'a': 1}}
NUMBERS = {'float': 3.0, 'np.float64': np.float64(3.0), '0-d array': np.array(3.0)}


def with_member(m, base=ww):
    s = list(base)
    s[1] = m
    return s


def member_rows():
    pp1 = [np.random.default_rng(5).standard_normal((2, 6, n)) for n in SHAPE]          # a direction's sample F_in=(2,)
    yy1 = [np.random.default_rng(6).standard_normal((2, 6, n)) for n in SHAPE]
    faces = {
        'probe_rescale_coordinates': (lambda s: fitting.probe_rescale_coordinates((), s, yy, scales),
                                      lambda s: prep.probe_rescale_coordinates((), s, yy, scales)),
        'apply_rescale_coordinates': (lambda s: fitting.apply_rescale_coordinates((), s, y_apply, scales),
                                      lambda s: prep.apply_rescale_coordinates((), s, y_apply, scales)),
        'probe_rescale_direction': (None, lambda s: prep.probe_rescale_direction((1,), s, yy1, 2.0)),
        'apply_rescale_direction': (None, lambda s: prep.apply_rescale_direction((1,), s, np.ones((2, 6)), 2.0)),
    }
    for fname, (front, back) in faces.items():
        base = pp1 if 'direction' in fname else ww
        for side, f in (('frontend fitting.', front), ('backend data_preparation.', back)):
            if f is None:
                continue
            for mname, m in MEMBERS.items():
                check('F5' if side.startswith('front') else 'F5b', side + fname + ' ' + mname,
                      lambda: f(with_member(m, base)), TypeError,
                      '%s: sample (mode 1) is one array (numpy or jax) of shape F_in_i+W+(N_i,); got a %s'
                      % (fname, type(m).__name__))
            for mname, m in NUMBERS.items():
                check('F5c', side + fname + ' ' + mname, lambda: f(with_member(m, base)), ValueError,
                      '%s: sample (mode 1) has shape (); an input jet has at least one axis, its mode edge last'
                      % fname)
            fixed('F5 fix', side + fname + ' np.asarray(list member)',
                  lambda: f(with_member(np.asarray(base[1].tolist()), base)), f(base))
            fixed('F5 jit', side + fname + ' the sample traced', lambda: jax.jit(
                lambda *s: flat(f(list(s)))[0])(*[jnp.asarray(a) for a in base]))
    oracle = lambda want: lambda s: LeastSquaresOracle().query(                                     # noqa: E731
        x.data, LeastSquaresBatch('probe', (), tuple(s), tuple(yy)), want)
    routes = {'engine probe z': lambda s: sv.sampling_variables('probe', frame.data, s, ('z',)),
              'engine apply z': lambda s: sv.sampling_variables('apply', frame.data, s, ('z',)),
              't3_probe': lambda s: probing.t3_probe(x.data, s), 't3_apply': lambda s: apply_.t3_apply(x.data, s),
              'tv_probe_transpose': lambda s: probing.tv_probe_transpose(frame.data, s, tuple(yy)),
              'oracle f': oracle(('f',)), 'oracle y_block_sumsq (sums only)': oracle(('y_block_sumsq',))}
    for route, f in routes.items():
        for mname, m in MEMBERS.items():
            check('F6 ' + mname, route, lambda: f(with_member(m)), TypeError,
                  'sampling_variables: every input is one array (numpy or jax); w[1] is a %s' % type(m).__name__)
        kind, out = run(lambda: f(with_member(3.0)))
        print('F6 number\t%s\t%s: %s' % (route, kind, str(out).splitlines()[0][:120] if kind != 'RUNS' else ''))
        fixed('F6 fix', route + ' np.asarray(list member)', lambda: f(with_member(np.asarray(ww[1].tolist()))), f(ww))
    fixed('F6 jit', 'ragged engine, the sample traced', lambda: jax.jit(
        lambda *s: sv.sampling_variables('probe', frame.data, list(s), ('z',))[0])(*[jnp.asarray(a) for a in ww]))
    fixed('F6 jit', 'oracle y_block_sumsq, the sample traced', lambda: jax.jit(
        lambda *s: LeastSquaresOracle().query(x.data, LeastSquaresBatch('probe', (), tuple(s), tuple(yy)),
                                              ('y_block_sumsq',))[0])(*[jnp.asarray(a) for a in ww]))
    index = (np.array([0, 1, 2]), [0, 1, 2], np.array([0, 2, 1]))            # entries: a list member still runs (K3)
    fixed('F6 entries', 'engine entries z, an index member a list', lambda: sv.sampling_variables(
        'entries', frame.data, index, ('z',)), sv.sampling_variables('entries', frame.data,
                                                                     tuple(np.asarray(i) for i in index), ('z',)))


# ------------------------------------------------------------------ E7, E8, E9
def E_rows():
    for layout, point, sample in (('uniform', ux, pww), ('ragged', x.data, ww)):
        bad = ut3.PackedVectors(np.zeros((3, 7)), SHAPE)
        check('E7', layout + ' held f a PackedVectors', lambda: sv.sampling_variables(
            'probe', point, sample, ('w',), held=sv.HeldVariables(f=bad)), TypeError,
            'sampling_variables: the held f is one array of shape (); got a PackedVectors (the held f has no mode axis; '
            'a PackedVectors holds a per-mode object)')
    c = rng.standard_normal(6)
    check('E7', 'uniform apply transpose, held Jp a PackedVectors', lambda: ut3s.ut3_apply_corewise_transpose(
        ux, pww, ut3.PackedVectors(np.zeros((3, 7)), SHAPE)), TypeError,
        'sampling_variables: the held Jp is one array of shape (6,); got a PackedVectors (the held Jp has no mode axis; '
        'a PackedVectors holds a per-mode object)')
    fixed('E7 fix', 'one array of the shape', lambda: ut3s.ut3_apply_corewise_transpose(ux, pww, c))
    # E8 on a frame padded unequally (rL=3, rR=5) and E9 on a point padded wider (N=7, n=4, r=4)
    ufu = ufvf.UT3Frame.from_t3frame(frame, N=7, nD=4, nU=4, rL=3, rR=5).data
    np.random.seed(7)
    var = t3m.MANIFOLD.randn(frame).variations.data
    w8 = ("sampling_variables: on a uniform frame the direction %s is one supercore, (d,)+K+C+%s; got a tuple (ragged);"
          " a UT3Variations' .data[:2] is (V, H), and ufv_conversions.t3variations_to_ut3variations(variations, N=7, "
          "nD=4, nU=4, rL=3, rR=5) converts ragged variations at this frame's widths")
    check('E8', 'V ragged', lambda: sv.sampling_variables('probe', ufu, pww, ('Jp',), variations=(tuple(var[0]),
                                                                                                  ufu[1])),
          TypeError, w8 % ('V', '(nU,N)'))
    conv = lambda: ufvc.t3variations_to_ut3variations(var, N=7, nD=4, nU=4, rL=3, rR=5)          # noqa: E731
    fixed('E8 fix', 'the converter with the named widths, then the engine, against ragged', lambda: packing.unpack_vectors(
        sv.sampling_variables('probe', ufu, pww, ('Jp',), variations=conv()[:2])[0], SHAPE),
        sv.sampling_variables('probe', frame.data, ww, ('Jp',), variations=var)[0], 1e-12)
    d = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
    w9 = ("sampling_variables: on a uniform frame the direction D_dot is one supercore, (d,)+K+C+(nD,N); got a tuple "
          "(ragged); a uniform tensor's .data[:2] is (D_dot, L_dot), and ut3_conversions.t3_to_ut3(direction, N=7, n=4, "
          "r=4) converts a ragged one at this frame's widths")
    check('E9', 'D_dot ragged', lambda: sv.sampling_variables('probe', ux, pww, ('Jp',), core_directions=(
        tuple(d.data[0]), ux[1])), TypeError, w9)
    fixed('E9 fix', 'the converter with the named widths, then the engine, against ragged', lambda: packing.unpack_vectors(
        sv.sampling_variables('probe', ux, pww, ('Jp',), core_directions=ut3c.t3_to_ut3(d.data, N=7, n=4, r=4)[:2])[0],
        SHAPE), sv.sampling_variables('probe', x.data, ww, ('Jp',), core_directions=d.data)[0], 1e-12)


# ------------------------------------------------------------------ C3, C4c, C8
def C_rows():
    hostile = dataclasses.replace(PV, array=np.where(packing.pack_vectors([np.ones_like(w) for w in ww], N=7) != 0,
                                                     PV.array, np.nan))
    r = hostile
    check('C3', 'probe_data_metric r a PackedVectors', lambda: jets.probe_data_metric((), r, None, None, None), TypeError,
          'probe_data_metric: r is a tuple or a list of d arrays (ragged) or one packed array; got a PackedVectors '
          '(its .unpack() is the ragged form)')
    fixed('C3 fix', '.unpack() then the call, against the ragged data', lambda: jets.probe_data_metric((), r.unpack(), None, None, None),
          jets.probe_data_metric((), tuple(ww), None, None, None))
    check('C4c', 'probe_data_metric packed r, full weight a PackedVectors', lambda: jets.probe_data_metric(
        (), pww, None, hostile, None), TypeError,
        'probe_data_metric: the full weight is in the form of r, one packed array; got a PackedVectors (its .array is '
        'the packed array, whose padding must be finite: this function holds no masks)')
    check('C8', 'affine_jet ww a PackedVectors', lambda: jets.affine_jet(hostile, ()), TypeError,
          'affine_jet: ww is a tuple or a list of d arrays (ragged) or one packed array; got a PackedVectors (its '
          '.unpack() is the ragged form)')


for section in (store_rows, member_rows, E_rows, C_rows):
    try:
        section()
    except Exception as e:                                           # noqa: BLE001 (a tool error, reported)
        import traceback
        print('TOOL ERROR in %s: %s' % (section.__name__, ''.join(traceback.format_exception_only(type(e), e))))
