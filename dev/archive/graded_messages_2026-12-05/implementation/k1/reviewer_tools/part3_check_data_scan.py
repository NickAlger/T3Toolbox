"""Reviewer 6, K1 part 3's prose round: which tests would part 3's `check_data` (y exact but each C axis 1 or full;
the probe modes with one C pattern) newly refuse? A pytest plugin, run on part 2's tree (`a6167bdb`):

    PYTHONPATH=<tree>:<this dir> python -B -m pytest -p part3_check_data_scan <files> -n 2 -q
    then: python part3_check_data_scan.py --report <log dir> <EXPECTED_RED.txt>

It wraps `jets._check_of_type_of_z` for `what == 'the data y'`: after today's check passes, it applies the new rule
(the same expected shapes) and records the node id when the new rule refuses. Nothing is changed in behaviour.
"""
import json
import os
import sys

import numpy as np

LOG_DIR = os.environ.get('P3SCAN_DIR', '/tmp/p3scan')


def _new_rule_refuses(kind, order, sample, value, stack_shape):
    m = len(order)
    F = tuple(n + 1 for n in order)
    C = tuple(int(n) for n in stack_shape)
    W = tuple(np.shape(sample)[1:]) if kind == 'entries' else tuple(np.shape(sample[0])[m:-1])
    first = (m if kind != 'entries' else 0) + len(W)
    loose = set(range(first, first + len(C)))
    if kind == 'probe':
        pairs = [(value[i], F + W + C + (int(np.shape(sample[i])[-1]),)) for i in range(len(sample))]
    else:
        pairs = [(value, (F + W + C) if kind == 'apply' else (W + C))]
    for array, expected in pairs:
        got = tuple(np.shape(array))
        if any(a != b and not (k in loose and a == 1) for k, (a, b) in enumerate(zip(got, expected))):
            return 'shape %s against %s' % (got, expected)
    if kind == 'probe':
        patterns = {tuple(np.shape(a)[k] for k in sorted(loose)) for a, _ in pairs}
        if len(patterns) > 1:
            return 'modes disagree in C: %s' % sorted(patterns)
    return None


def pytest_configure(config):
    import t3toolbox.backend.jets as jets
    original = jets._check_of_type_of_z

    def wrapped(kind, order, sample, value, stack_shape, what):
        original(kind, order, sample, value, stack_shape, what)
        if what == 'the data y':
            why = _new_rule_refuses(kind, order, sample, value, stack_shape)
            if why is not None:
                node = os.environ.get('PYTEST_CURRENT_TEST', '?').rsplit(' (', 1)[0]
                os.makedirs(LOG_DIR, exist_ok=True)
                with open(os.path.join(LOG_DIR, 'hits_%d.jsonl' % os.getpid()), 'a') as f:
                    f.write(json.dumps(dict(node=node, kind=kind, order=list(order), why=why)) + '\n')
    jets._check_of_type_of_z = wrapped


def report(log_dir, expected_red):
    hits = []
    for name in os.listdir(log_dir):
        with open(os.path.join(log_dir, name)) as f:
            hits += [json.loads(line) for line in f]
    red = set()
    with open(expected_red) as f:
        for line in f:
            for token in line.split():
                if '::' in token:
                    red.add(token.split('[')[0])
    nodes = {}
    for h in hits:
        nodes.setdefault(h['node'].split('[')[0], []).append(h)
    print('%d calls newly refused, in %d nodes' % (len(hits), len(nodes)))
    for node in sorted(nodes):
        tag = 'RED-ALREADY' if node in red else 'NEW-RED?'
        print('%-12s %s  (%d calls; e.g. %s %s: %s)' % (tag, node, len(nodes[node]), nodes[node][0]['kind'],
                                                    nodes[node][0]['order'], nodes[node][0]['why']))


if __name__ == '__main__' and sys.argv[1] == '--report':
    report(sys.argv[2], sys.argv[3])
