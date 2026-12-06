#!/usr/bin/env python3
"""K3 part T's recording shim (the design's S2 item 3): instrument a SCRATCH COPY of the library so that every entry
of the ragged layer that is handed one array where K3 takes a sequence logs the running test node.

    python3 index_shim.py TREE            # TREE: a scratch copy (t3toolbox/ + tests/); edits TREE/t3toolbox in place
    K3_SHIM_LOG=FILE pytest ...           # then run the tests there; one line per (node, tag, worker), deduplicated
    python3 index_shim.py --report FILE [VLOG]   # the nodes by tag; with the -v log, the coverage

The records are written by code inserted in the library's functions (not by patching module attributes), so they
cannot be lost to a reload or to xdist; the node is read from PYTEST_CURRENT_TEST. Coverage: every node that reaches
the engine at all writes one TOUCH record, so the report states how many nodes the shim saw against the suite's count.
Tags: ENGINE-INDEX / ENGINE-SAMPLE / ENGINE-Y / ENGINE-HELD (the engine on a ragged frame, not called from the ragged
frontend), FACE-UNIFORM (a t3_*/tv_* face given a uniform object), FRONTEND (the ragged frontend's _as_index given an
array), ONE-HOT, DENSE-ENTRIES, AMBIENT-ENTRIES, AMBIENT-WW / DENSE-WW (probe, apply), SDEF (the dense reference),
BATCH-CHECK / BATCH-Y (the batch's check, through jets), ORACLE-Y (the oracle's own sums on a ragged frame),
UNIFORM-TUPLE (the uniform layer given an index that is not one array: a fixture shared by both layers converted at
its making, which K4 and K5 would have to convert again), TOUCH.
"""
import ast
import collections
import os
import sys

SHIM = r'''
import os as _os, sys as _sys
_seen = set()


def rec(tag):
    node = _os.environ.get('PYTEST_CURRENT_TEST', '?').rsplit(' (', 1)[0]
    if (node, tag) in _seen:
        return
    _seen.add((node, tag))
    path = _os.environ.get('K3_SHIM_LOG')
    if path:
        with open(path, 'a') as fh:
            fh.write('%s\t%s\t%s\n' % (node, tag, _os.environ.get('PYTEST_XDIST_WORKER', '-')))


def is_array(x):
    from t3toolbox.backend.common import is_ndarray
    return is_ndarray(x)


def from_files(*names, depth=12):
    f = _sys._getframe(2)
    for _ in range(depth):
        if f is None:
            return False
        if _os.path.basename(f.f_code.co_filename) in names:
            return True
        f = f.f_back
    return False


def caller_is_face():
    f = _sys._getframe(2)
    return (_os.path.basename(f.f_code.co_filename) in ('probing.py', 'apply.py', 'entries.py')
            and f.f_code.co_name.startswith(('t3_', 'tv_')))
'''

FRONT = ("'tucker_tensor_train.py', 'manifold.py'")
INSERTS = [
    ('backend/sampling_variables.py', 'sampling_variables', '''
import t3toolbox._k3shim as _k3
_k3.rec('TOUCH')
if not _k3.is_array(frame[0]) and not _k3.from_files(%s):
    if kind == 'entries' and _k3.is_array(sample): _k3.rec('ENGINE-INDEX')
    if kind != 'entries' and _k3.is_array(sample): _k3.rec('ENGINE-SAMPLE')
    if kind == 'probe' and (_k3.is_array(y) or _k3.is_array(full_weight)): _k3.rec('ENGINE-Y')
    if kind == 'probe' and held is not None and any(_k3.is_array(held[n]) for n in held.keys() if n in ('Jp', 'r', 'z')): _k3.rec('ENGINE-HELD')
if _k3.is_array(frame[0]) and _k3.caller_is_face(): _k3.rec('FACE-UNIFORM')
if _k3.is_array(frame[0]) and kind == 'entries' and not _k3.is_array(sample): _k3.rec('UNIFORM-TUPLE')
''' % FRONT),
    ('tucker_tensor_train.py', '_as_index', '''
import t3toolbox._k3shim as _k3
if _k3.is_array(index) and _sys_caller_ragged(): _k3.rec('FRONTEND')
if not _k3.is_array(index) and not _sys_caller_ragged(): _k3.rec('UNIFORM-TUPLE')
'''),
    ('backend/jets.py', 'index_to_one_hot', '''
import t3toolbox._k3shim as _k3
if _k3.is_array(index): _k3.rec('ONE-HOT')
'''),
    ('backend/entries.py', 'dense_entries', '''
import t3toolbox._k3shim as _k3
if _k3.is_array(index): _k3.rec('DENSE-ENTRIES')
'''),
    ('backend/entries.py', 't3_entries_ambient_transpose', '''
import t3toolbox._k3shim as _k3
if _k3.is_array(index): _k3.rec('AMBIENT-ENTRIES')
'''),
    ('backend/probing.py', 't3_probe_ambient_transpose', '''
import t3toolbox._k3shim as _k3
if _k3.is_array(ww) or _k3.is_array(c): _k3.rec('AMBIENT-WW')
'''),
    ('backend/apply.py', 't3_apply_ambient_transpose', '''
import t3toolbox._k3shim as _k3
if _k3.is_array(ww): _k3.rec('AMBIENT-WW')
'''),
    ('backend/probing.py', 'dense_probe', '''
import t3toolbox._k3shim as _k3
if _k3.is_array(ww): _k3.rec('DENSE-WW')
'''),
    ('backend/apply.py', 'dense_apply', '''
import t3toolbox._k3shim as _k3
if _k3.is_array(ww): _k3.rec('DENSE-WW')
'''),
    ('backend/sampling_definitions.py', '_setting', '''
import t3toolbox._k3shim as _k3
if _k3.is_array(sample): _k3.rec('SDEF')
'''),
    ('backend/jets.py', 'check_sample', '''
import t3toolbox._k3shim as _k3
if _k3.is_array(sample) and _k3.from_files('fitting.py', depth=2): _k3.rec('BATCH-CHECK')
'''),
    ('backend/jets.py', 'check_data', '''
import t3toolbox._k3shim as _k3
if kind == 'probe' and _k3.is_array(y): _k3.rec('BATCH-Y')
'''),
    ('backend/fitting.py', '_y_metric_y_terms', '''
import t3toolbox._k3shim as _k3
if not _k3.is_array(frame[0]) and batch.kind == 'probe' and (_k3.is_array(batch.y) or _k3.is_array(batch.full_weight)): _k3.rec('ORACLE-Y')
'''),
]
CALLER = '''

def _sys_caller_ragged():
    import sys, os
    f = sys._getframe(2)
    return os.path.basename(f.f_code.co_filename) in ('tucker_tensor_train.py', 'manifold.py')
'''


def instrument(tree):
    lib = os.path.join(tree, 't3toolbox')
    with open(os.path.join(lib, '_k3shim.py'), 'w') as fh:
        fh.write(SHIM)
    by_file = collections.defaultdict(list)
    for rel, name, code in INSERTS:
        by_file[rel].append((name, code))
    for rel, items in by_file.items():
        path = os.path.join(lib, rel)
        lines = open(path).read().split('\n')
        mod = ast.parse('\n'.join(lines))
        defs = {n.name: n for n in mod.body if isinstance(n, ast.FunctionDef)}
        todo = []
        for name, code in items:
            fn = defs[name]
            body = fn.body
            first = body[1] if (isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], 'value', None),
                                                                              ast.Constant)) else body[0]
            indent = ' ' * first.col_offset
            todo.append((first.lineno - 1, [indent + l for l in code.strip('\n').split('\n')]))
        for at, new in sorted(todo, reverse=True):
            lines[at:at] = new
        if rel == 'tucker_tensor_train.py':
            lines.append(CALLER)
        open(path, 'w').write('\n'.join(lines))
    print('instrumented', len(INSERTS), 'functions in', lib)


def report(log, vlog=None):
    recs = collections.defaultdict(set)
    for line in open(log):
        node, tag, _ = line.rstrip('\n').split('\t')
        recs[tag].add(node)
    touched = recs.pop('TOUCH', set())
    arrays = set().union(*recs.values()) if recs else set()
    print('nodes that reached the engine (TOUCH): %d' % len(touched))
    if vlog:
        import gzip
        op = gzip.open if vlog.endswith('.gz') else open
        run = set()
        for line in op(vlog, 'rt'):
            for tok in line.split():
                if tok.startswith('tests/') and '::' in tok:
                    run.add(tok)
        print('nodes in the -v log: %d; TOUCH nodes not in it: %d' % (len(run), len(touched - run)))
    print('nodes handing one array to the ragged layer: %d' % len(arrays))
    for tag in sorted(recs):
        print('  %-16s %d' % (tag, len(recs[tag])))
    for node in sorted(arrays):
        print('%s\t%s' % (node, ','.join(sorted(t for t in recs if node in recs[t]))))


if __name__ == '__main__':
    if sys.argv[1] == '--report':
        report(*sys.argv[2:])
    else:
        instrument(sys.argv[1])
