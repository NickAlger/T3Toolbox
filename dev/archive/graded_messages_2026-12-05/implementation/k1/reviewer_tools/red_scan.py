"""Reviewer 5: a pytest plugin that PREDICTS part 2's red, and later REPAIRS it to show what a red node hides.

    # predict (on the tree BEFORE part 2, a68a8989): every engine call is checked against part 2's rule (note §4.2,
    # my own reading, below) with the oracle's weight read as the bridge will pass it (full_weight=batch.weight);
    # the call then runs as today, so no outcome changes. Writes one JSON per xdist worker.
    RED_SCAN=predict RED_SCAN_OUT=<dir> PYTHONPATH=<tree>:<this folder> python -B -m pytest -p red_scan <tree>/tests -n 2 -q

    # repair (on part 2's tree, on the expected-red nodes only): an engine call made THROUGH THE ORACLE that the new
    # rule refuses for y or the full weight is retried with the same values written out to the legal shape
    # (np.broadcast_to of the size-1 structural axes; a mode-leading array split per mode). Every red node must then
    # go green, but those whose subject is the refusal itself: anything still red is an assertion the red was hiding.
    RED_SCAN=repair RED_SCAN_OUT=<dir> PYTHONPATH=<tree>:<this folder> python -B -m pytest -p red_scan <nodes...> -n 2

    python3 red_scan.py --self-test        # the rule below against engine_refusals' expectations (no pytest, no library)

Each record: nodeid, the subtest labels open at the call (patched unittest subTest), route ('oracle' if
LeastSquaresOracle.query is on the stack, else 'direct'), and the violations ('y: W axis 0 of size 1, expected 3', ...).
A direct call with the keyword weight= is recorded as 'keyword weight= (TypeError after part 2)': part 2 rewrites the
tests that do this (prose 3.11 item 5); one it does not rewrite is red. red_compare.py reads the JSON files.
"""
import contextlib
import json
import os
import sys

import numpy as np

STATE = {'node': None, 'subtests': [], 'records': [], 'repaired': []}


# --------------------------------------------------------------------------------------------------------------------
# part 2's rule, my reading of note §4.2 (independent of the engine's code)
# --------------------------------------------------------------------------------------------------------------------

def setting(kind, frame, sample, order):
    uniform = not isinstance(frame[0], (tuple, list))
    D = frame[0]
    d = int(np.shape(D)[0]) if uniform else len(D)
    C = tuple(np.shape(D)[1:-2]) if uniform else tuple(np.shape(D[0])[:-2])
    m = len(order)
    if kind == 'entries':
        W = tuple(np.shape(sample)[1:])
    elif isinstance(sample, (tuple, list)):
        W = tuple(np.shape(sample[0])[m:-1])
    else:
        W = tuple(np.shape(sample)[1 + m:-1])
    if uniform:
        real_N, packed_N = tuple(int(n) for n in frame[-2]), int(np.shape(D)[-1])
    else:
        real_N = tuple(int(np.shape(B)[-1]) for B in D)
        packed_N = None
    return dict(kind=kind, uniform=uniform, d=d, C=C, W=W, m=m, F=tuple(n + 1 for n in order), real_N=real_N,
                packed_N=packed_N)


def arrays_of(S, value):
    """(arrays, edges, errors): a probe object read per mode with the edge each must have."""
    if S['kind'] != 'probe':
        if isinstance(value, (tuple, list)):
            return None, None, ['a %s for the %s kind' % (type(value).__name__, S['kind'])]
        return [value], [None], []
    if isinstance(value, (tuple, list)):
        arrays = list(value)
        edges = list(S['real_N'])
    else:
        if np.ndim(value) < 1:
            return None, None, ['a probe object of rank 0']
        arrays = [value[i] for i in range(np.shape(value)[0])]
        edges = [S['packed_N']] * S['d'] if S['uniform'] else list(S['real_N'])
    if len(arrays) != S['d']:
        return None, None, ['%d arrays where d = %d' % (len(arrays), S['d'])]
    return arrays, edges, []


def rule(S, what, value):
    """Violations of part 2's rule for y ('y') or a full weight ('full'); [] if legal."""
    if value is None:
        return []
    arrays, edges, errs = arrays_of(S, value)
    if errs:
        return ['%s: %s' % (what, e) for e in errs]
    m, W, C, F = S['m'], S['W'], S['C'], S['F']
    lead = F if S['kind'] != 'entries' else ()
    out, patterns = [], set()
    for i, (a, e) in enumerate(zip(arrays, edges)):
        shape = tuple(np.shape(a))
        want = lead + W + C + ((e,) if S['kind'] == 'probe' else ())
        if len(shape) != len(want):
            out.append('%s mode %d: rank %d, expected %d (%s)' % (what, i, len(shape), len(want), want))
            continue
        kinds = ['F'] * len(lead) + ['W'] * len(W) + ['C'] * len(C) + (['edge'] if S['kind'] == 'probe' else [])
        pattern = []
        for ax, (got, exp, k) in enumerate(zip(shape, want, kinds)):
            may_be_one = k == 'C' or (k == 'W' and what == 'full')
            if got == exp:
                pattern.append(False if exp != 1 or not may_be_one else True)
                continue
            if got == 1 and may_be_one:
                pattern.append(True)
                continue
            out.append('%s mode %d: %s axis %d has size %d, expected %d' % (what, i, k, ax, got, exp))
        patterns.add(tuple(p for p, k in zip(pattern, kinds) if k in ('W', 'C')))
    if S['kind'] == 'probe' and len(patterns) > 1 and not out:
        out.append('%s: the modes disagree in their size-1 stack axes (np.broadcast_to)' % what)
    return out


def block_rule(S, value):
    if value is None:
        return []
    if isinstance(value, (tuple, list)):
        return ['block: a %s (TypeError)' % type(value).__name__]
    want = ((S['d'],) + S['F']) if S['kind'] == 'probe' else (S['F'] if S['kind'] == 'apply' else ())
    return [] if tuple(np.shape(value)) == want else ['block: shape %s, expected %s' % (np.shape(value), want)]


# --------------------------------------------------------------------------------------------------------------------
# the repair: the same values written out to the legal shape
# --------------------------------------------------------------------------------------------------------------------

def written_out(S, what, value):
    arrays, edges, errs = arrays_of(S, value)
    if errs:
        return value
    m, W, C, F = S['m'], S['W'], S['C'], S['F']
    lead = F if S['kind'] != 'entries' else ()
    out = []
    for a, e in zip(arrays, edges):
        shape = tuple(np.shape(a))
        want = lead + W + C + ((e,) if S['kind'] == 'probe' else ())
        target = want                               # every axis written out: legal for y and the full weight alike
        xb = np
        if type(a).__module__.startswith('jax'):    # a jax array or a tracer: broadcast it in jax
            import jax.numpy as xb
        out.append(xb.broadcast_to(a if xb is not np else np.asarray(a), target))
    if S['kind'] != 'probe':
        return out[0]
    if S['uniform'] and not isinstance(value, (tuple, list)):
        return (xb if xb is not np else np).stack(out)
    return tuple(out)


# --------------------------------------------------------------------------------------------------------------------
# the plugin
# --------------------------------------------------------------------------------------------------------------------

def via_oracle():
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_name == 'query' and f.f_code.co_filename.endswith('fitting.py'):
            return True
        f = f.f_back
    return False


def wrap(sv, mode):
    original = sv.sampling_variables

    def wrapped(kind, frame, sample, want, *args, **kw):
        route = 'oracle' if via_oracle() else 'direct'
        try:
            S = setting(kind, frame, sample, kw.get('order', ()))
        except Exception:                               # noqa: BLE001 -- a call the engine refuses anyway
            S = None
        if mode == 'predict' and S is not None:
            full = kw.get('full_weight', kw.get('weight'))
            v = rule(S, 'y', kw.get('y')) + rule(S, 'full', full) + block_rule(S, kw.get('block_weight'))
            if 'weight' in kw and route == 'direct':
                v.append('keyword weight= (TypeError after part 2)')
            if v:
                STATE['records'].append(dict(node=STATE['node'], subtests=list(STATE['subtests']), route=route,
                                             kind=kind, violations=v))
            return original(kind, frame, sample, want, *args, **kw)
        try:
            return original(kind, frame, sample, want, *args, **kw)
        except ValueError as e:
            if mode != 'repair' or route != 'oracle' or S is None:
                raise
            fixed, changed = dict(kw), False
            for key, what in (('y', 'y'), ('full_weight', 'full')):
                if rule(S, what, kw.get(key)):
                    fixed[key], changed = written_out(S, what, kw.get(key)), True
            if not changed:
                raise
            STATE['repaired'].append(dict(node=STATE['node'], subtests=list(STATE['subtests']), error=str(e)[:200]))
            return original(kind, frame, sample, want, *args, **fixed)
    sv.sampling_variables = wrapped


def pytest_configure(config):
    mode = os.environ.get('RED_SCAN')
    if mode not in ('predict', 'repair'):
        return
    import unittest
    import t3toolbox.backend.sampling_variables as sv
    wrap(sv, mode)
    import t3toolbox.backend.fitting as bfit           # the oracle calls sv.sampling_variables by attribute
    assert bfit.sampling_variables is sv
    original_subtest = unittest.TestCase.subTest

    @contextlib.contextmanager
    def subTest(self, msg=None, **params):
        label = ', '.join('%s=%r' % kv for kv in params.items()) if params else repr(msg)
        STATE['subtests'].append(label)
        try:
            with original_subtest(self, msg, **params):
                yield
        finally:
            STATE['subtests'].pop()
    unittest.TestCase.subTest = subTest


def pytest_runtest_setup(item):
    STATE['node'] = item.nodeid


def pytest_unconfigure(config):
    mode = os.environ.get('RED_SCAN')
    if mode not in ('predict', 'repair'):
        return
    out = os.environ.get('RED_SCAN_OUT', '.')
    os.makedirs(out, exist_ok=True)
    worker = os.environ.get('PYTEST_XDIST_WORKER', 'main')
    with open(os.path.join(out, '%s_%s.json' % (mode, worker)), 'w') as fh:
        json.dump(dict(records=STATE['records'], repaired=STATE['repaired']), fh)


# --------------------------------------------------------------------------------------------------------------------
# self-test: the rule against engine_refusals' expectations, with no engine call
# --------------------------------------------------------------------------------------------------------------------

def self_test():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import engine_refusals as er
    rows, bad = 0, 0

    def check(P, label, expect, obj, which):
        nonlocal rows, bad
        S = setting(P['kind'], P['frame'], P['smp'], P['order'])
        v = block_rule(S, obj) if which == 'block_weight' else rule(S, 'y' if which == 'y' else 'full', obj)
        got = 'ok' if not v else ('TypeError' if any('TypeError' in x for x in v) else 'ValueError')
        rows += 1
        if got != expect:
            bad += 1
            print('MISMATCH %s %s %s: expect %s, rule says %s %s' % (P['kind'], P['layout'], label, expect, got, v))
    er.row = lambda api, P, label, expect, obj, which, need_broadcast_to=False: check(P, label, expect, obj, which)
    for kind in ('probe', 'apply', 'entries'):
        for layout in ('ragged', 'uniform'):
            er.table('new', kind, layout)
    for layout in ('ragged', 'uniform'):
        er.two_variables('new', layout)
    print('self-test: %d rows, %d mismatches' % (rows, bad))


if __name__ == '__main__' and '--self-test' in sys.argv:
    self_test()
