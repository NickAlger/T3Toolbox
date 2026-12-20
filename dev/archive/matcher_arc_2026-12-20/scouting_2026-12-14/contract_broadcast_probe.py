"""Written against the interpreter as it stood before stage B1 (2026-12-15); kept for the record. It no longer
runs: `contract` now refuses what it recorded, and `_expanded_subscripts` returns a pair.

A pytest plugin (test-time only, nothing in the repo changes): wrap `contractions.contract` and
record every call in which one einsum letter is given the size 1 by one operand and a size > 1 by
another, that is, every call that relies on numpy's size-1 broadcasting on a labelled axis.

Use:  PYTHONPATH=<repo>:<this folder> python -m pytest tests -q -n 4 -p contract_broadcast_probe
Each process writes  <this folder>/out/broadcast_<pid>.json  when it ends.
"""
import collections
import json
import os
import sys

import t3toolbox.backend.base.contractions as contractions

_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
_REPO = '/home/nick/repos/T3Toolbox/'
_original = contractions.contract
_calls = collections.Counter()          # (site, subscripts) -> number of calls
_broadcasts = collections.Counter()     # (site, subscripts, group or letter) -> number of broadcasting calls
_examples = {}                          # the same key -> one example of the shapes


def _site():
    frame = sys._getframe(2)
    return '%s:%d' % (frame.f_code.co_filename.replace(_REPO, ''), frame.f_lineno)


def _letter_owner(subscripts, expanded):
    """Map each letter of the expanded string to the group (or single letter) it came from, by walking
    the two strings' first terms in step. Fresh letters of one group are consecutive in the expansion."""
    owner = {}
    grouped_terms = subscripts.replace(' ', '').replace('->', ',').split(',')
    expanded_terms = expanded.replace('->', ',').split(',')
    for g_term, e_term in zip(grouped_terms, expanded_terms):
        singles = [ch for ch in g_term if not ch.isupper()]
        groups = [ch for ch in g_term if ch.isupper()]
        if len(groups) == 1:                                   # the split is readable without the solver
            n_group = len(e_term) - len(singles)
            pos = 0
            for ch in g_term:
                if ch.isupper():
                    for e in e_term[pos:pos + n_group]:
                        owner.setdefault(e, ch)
                    pos += n_group
                else:
                    owner.setdefault(e_term[pos], ch)
                    pos += 1
        elif not groups:
            for ch, e in zip(g_term, e_term):
                owner.setdefault(e, ch)
    return owner


def _probing_contract(subscripts, *operands, **group_lens):
    result = _original(subscripts, *operands, **group_lens)
    try:
        site = _site()
        _calls[(site, subscripts)] += 1
        lens = tuple(sorted((k[4], int(v)) for k, v in group_lens.items()))
        expanded = contractions._expanded_subscripts(subscripts, tuple(op.ndim for op in operands), lens)
        sizes = collections.defaultdict(set)
        for term, op in zip(expanded.split('->')[0].split(','), operands):
            for letter, size in zip(term, op.shape):
                sizes[letter].add(int(size))
        mixed = [letter for letter, ss in sizes.items() if 1 in ss and len(ss) > 1]
        if mixed:
            owner = _letter_owner(subscripts, expanded)
            for name in sorted({owner.get(letter, '?') for letter in mixed}):
                key = (site, subscripts, name)
                _broadcasts[key] += 1
                _examples.setdefault(key, [tuple(int(s) for s in op.shape) for op in operands])
    except Exception as e:                                     # the probe never breaks a test
        _broadcasts[('probe-error', type(e).__name__, str(e)[:80])] += 1
    return result


def pytest_configure(config):
    contractions.contract = _probing_contract


def pytest_unconfigure(config):
    contractions.contract = _original
    os.makedirs(_OUT, exist_ok=True)
    rows = [{'site': k[0], 'subscripts': k[1], 'on': k[2], 'broadcasting_calls': n,
             'all_calls': _calls.get((k[0], k[1]), 0), 'example_shapes': _examples.get(k)}
            for k, n in _broadcasts.items()]
    with open(os.path.join(_OUT, 'broadcast_%d.json' % os.getpid()), 'w') as f:
        json.dump({'distinct_sites_called': len(_calls), 'total_calls': sum(_calls.values()), 'rows': rows}, f)
