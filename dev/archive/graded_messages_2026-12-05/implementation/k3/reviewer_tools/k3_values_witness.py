#!/usr/bin/env python3
"""K3 reviewer: the witness of what K3 claims not to change -- "the same numbers as before K3 on converted inputs"
(plan §7, K3's row) -- bitwise, and the messages of the refusals K3 does not touch.

    PYTHONPATH=<tree> python -B k3_values_witness.py OUT.json --form old     # today: the index one (d,)+W array
    PYTHONPATH=<tree> python -B k3_values_witness.py OUT.json --form new     # K3: the index a tuple, tuple(index)
    python3 k3_values_witness.py --diff OLD.json NEW.json                     # exit 1 on any difference

Every entries entry point (the ragged frontend of TuckerTensorTrain and T3Tangent; the backend t3_/tv_; the engine
with z, Jp, f, g, the held routes and a weighted y; the dense reference; index_to_one_hot; the batch's check, take,
n_measurements and data_metric; the oracle's query on a ragged frame and, through pack_batch, on a uniform one; the
uniform frontend, which K3 does not touch), at W = (), (7,), (2, 3), C = () and (2,), K = (3,) for the tangent rows.
Values are recorded as their exact bytes (sha1 of the float64 / float32 buffer, dtype and shape): K3 moves the form,
not the arithmetic, so bitwise is the bar (BRIEF: "bitwise where the computation only moves"). The probe and apply
rows (inputs unchanged) are the control. Refusals are recorded as `type: message` with the form-related ones
(K3's to change) marked by key so the diff can be read by class.
"""
import hashlib
import json
import sys

if len(sys.argv) > 1 and sys.argv[1] == '--diff':
    a, b = (json.load(open(p)) for p in sys.argv[2:4])
    keys = sorted(set(a) | set(b))
    diff = [k for k in keys if a.get(k) != b.get(k)]
    for k in diff:
        print('DIFF', k, '\n   old:', a.get(k), '\n   new:', b.get(k))
    print('%d keys, %d differ' % (len(keys), len(diff)))
    print('RESULT:', 'PASS' if not diff else 'FAIL')
    sys.exit(1 if diff else 0)

import numpy as np

import t3toolbox as t3
import t3toolbox.manifold as t3m
import t3toolbox.frame_variations_format as bvf
import t3toolbox.backend.entries as bentries
import t3toolbox.backend.probing as bprobing
import t3toolbox.backend.jets as jets
import t3toolbox.backend.fitting as bfit
import t3toolbox.backend.uniform_fitting as ufit
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.sampling_definitions as sdef

out_path = sys.argv[1]
form = sys.argv[sys.argv.index('--form') + 1] if '--form' in sys.argv else 'old'
record = {}


def h(value):
    '''Exact: the bytes of every leaf, with dtype and shape.'''
    if isinstance(value, (tuple, list)):
        return [h(v) for v in value]
    if value is None:
        return None
    if hasattr(value, 'data') and not isinstance(value, np.ndarray) and hasattr(value, 'shape') is False:
        return h(value.data)
    a = np.asarray(value)
    if a.dtype == object:
        return 'object'
    return '%s%s:%s' % (a.dtype, a.shape, hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16])


def rec(key, fn):
    try:
        record[key] = h(fn())
    except Exception as e:                                       # noqa: BLE001
        record[key] = '%s: %s' % (type(e).__name__, str(e)[:200])


def I(index):
    '''The index in the form of the tree under test: old = one (d,)+W array; new = its tuple.'''
    return np.asarray(index) if form == 'old' else tuple(np.asarray(m) for m in index)


SHAPE = (4, 5, 6)
for C in ((), (2,)):
    np.random.seed(1)
    x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
    frame, variations = bvf.t3_orthogonal_representations(x)
    K = (3,)
    vars_K = bvf.T3Variations(*[tuple(np.random.randn(*(K + np.shape(a))) for a in part)
                                for part in variations.data])
    vK = t3m.T3Tangent(frame, vars_K)
    xdot = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), stack_shape=C).data
    for W in ((), (7,), (2, 3)):
        tag = 'C=%s W=%s' % (C, W)
        idx = [np.random.randint(-N, N, size=W) for N in SHAPE]           # negatives included: they wrap
        c = np.random.randn(*(W + C))
        cK = np.random.randn(*(W + K + C))
        y = np.random.randn(*(W + C))
        bw = 0.5
        fw = np.random.rand(*(W + C)) + 0.5
        rec('frontend x.entries ' + tag, lambda: x.entries(I(idx)))
        rec('frontend x.entries_corewise_tangent ' + tag, lambda: x.entries_corewise_tangent(I(idx), xdot))
        rec('frontend x.entries_corewise_transpose ' + tag, lambda: x.entries_corewise_transpose(I(idx), c))
        rec('frontend x.entries_corewise_hessian ' + tag, lambda: x.entries_corewise_hessian(I(idx), c, xdot))
        rec('frontend v.entries K ' + tag, lambda: vK.entries(I(idx)))
        rec('frontend T3Tangent.entries_transpose K ' + tag,
            lambda: t3m.T3Tangent.entries_transpose(frame, I(idx), cK).variations.data)
        if C == ():
            rec('frontend entries_ambient_transpose ' + tag,
                lambda: t3.TuckerTensorTrain.entries_ambient_transpose(I(idx), SHAPE, c, sum_over_samples=True))
        rec('backend t3_entries ' + tag, lambda: bentries.t3_entries(x.data, I(idx)))
        rec('backend tv_entries ' + tag, lambda: bentries.tv_entries(frame.data, vars_K.data, I(idx)))
        rec('backend tv_entries_transpose ' + tag, lambda: bentries.tv_entries_transpose(frame.data, I(idx), cK))
        rec('backend index_to_one_hot ' + tag, lambda: jets.index_to_one_hot(I(idx), SHAPE))
        for want in (('z',), ('Jp',), ('f', 'g'), ('xi', 'mu', 'nu')):
            rec('engine frame %s %s' % (want, tag), lambda: sv.sampling_variables(
                'entries', frame.data, I(idx), want, variations=vars_K.data if 'Jp' in want else None,
                y=y if 'f' in want else None, block_weight=bw if 'f' in want else None,
                full_weight=fw if 'f' in want else None))
        rec('engine point Kp held r ' + tag, lambda: sv.sampling_variables(
            'entries', x.data, I(idx), ('Kp',), held=sv.HeldVariables(r=c), core_directions=xdot))
        rec('engine sum_over_samples=False ' + tag, lambda: sv.sampling_variables(
            'entries', frame.data, I(idx), ('V_tilde',), y=y, sum_over_samples=False))
        if C == ():                                              # the reference has no C (its docstring)
            rec('reference z ' + tag, lambda: sdef.z('entries', frame.data, I(idx)))
            rec('reference f ' + tag, lambda: sdef.f('entries', frame.data, I(idx), y=y, block_weight=bw,
                                                     full_weight=fw))
            rec('reference V_tilde ' + tag, lambda: sdef.V_tilde('entries', frame.data, I(idx), y=y))
        if C == () and W != ():
            batch = bfit.LeastSquaresBatch('entries', (), I(idx), y, block_weight=bw, full_weight=fw)
            rec('batch check ' + tag, lambda: batch.check(SHAPE))
            rec('batch n_measurements ' + tag, lambda: batch.n_measurements)
            rec('batch take ' + tag, lambda: (lambda b: (tuple(np.asarray(m) for m in b.sample) if form == 'new'
                                                         else tuple(np.asarray(b.sample)), b.y, b.full_weight,
                                                         b.minibatch_scale))(batch.take(np.array([0, 1]))))
            rec('batch data_metric ' + tag, lambda: batch.data_metric(c))
            oracle = bfit.LeastSquaresOracle()
            rec('oracle ragged f g ' + tag, lambda: oracle.query(frame.data, batch, ('f', 'g')))
            ux = t3.UniformTuckerTensorTrain.from_t3(x)
            ubatch = ufit.pack_batch(batch)
            rec('pack_batch index ' + tag, lambda: ubatch.sample)
            import t3toolbox.uniform_frame_variations_format as ubv
            uframe, _ = ubv.ut3_orthogonal_representations(ux)
            rec('oracle uniform f g ' + tag, lambda: oracle.query(uframe.data, ubatch, ('f', 'g')))
            rec('uniform frontend ux.entries(array) ' + tag, lambda: ux.entries(np.asarray(idx)))
    # the control: probe and apply, inputs unchanged
    ww = [np.random.randn(7, N) for N in SHAPE]
    rec('control probe C=%s' % (C,), lambda: x.probe(ww))
    rec('control apply C=%s' % (C,), lambda: x.apply(ww))
    rec('control probe_corewise_transpose C=%s' % (C,),
        lambda: x.probe_corewise_transpose(ww, [np.random.randn(*((7,) + C + (N,))) for N in SHAPE]))
    rec('control t3_probe C=%s' % (C,), lambda: bprobing.t3_probe(x.data, ww))

# the old call form, through the translation (it keeps taking the (d,)+W array)
np.random.seed(2)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
x0 = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
idx = np.stack([np.random.randint(0, N, size=(40,)) for N in SHAPE])
import io
import contextlib
with contextlib.redirect_stdout(io.StringIO()):
    rec('old form gradient_descent entries', lambda: t3.gradient_descent(
        t3.MANIFOLD, 'entries', idx, x.entries(I(idx)), x0, n_iter=3)[0].data)
    pp = [np.random.randn(40, N) for N in SHAPE]
    rec('old form gradient_descent entries_derivatives', lambda: t3.gradient_descent(
        t3.MANIFOLD, 'entries_derivatives', (idx, pp), np.random.randn(2, 40), x0, order=1, n_iter=2)[0].data)

json.dump(record, open(out_path, 'w'), indent=0, sort_keys=True)
n_err = sum(1 for v in record.values() if isinstance(v, str) and ':' in v and v.split(':')[0].endswith('Error'))
print('%d records (%d refusals) -> %s' % (len(record), n_err, out_path))
