"""Survey H, question 1: the signature comments that write a shape as kind alternatives, grouped by file and function,
and classed by what the graded-messages refactor plans for each function (dissolved by the K6 split, or kind-generic
by design after Part 1).

The set: comments of survey/signature_corpus.jsonl (self/cls excluded) matching

    \\b(probe|apply|entries)\\s+(len=|shape|elm_shape|\\(|[A-Z]\\w*\\+|\\[|\\(\\))

a kind word followed by a shape. This reproduces survey A's count (124, A_language_census.md section c item 7)
exactly, and contains every row of F_comment_lint.jsonl under the rule kind_alts (107). The classes are read off
the refactor's records (H_refactor_plans.md section 1), not inferred from the code.

Usage:  python3 -I h_kind_alts.py            (run from anywhere; reads ../survey/)
"""
import collections
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SURVEY = os.path.join(HERE, '..', 'survey')
RX = re.compile(r'\b(probe|apply|entries)\s+(len=|shape|elm_shape|\(|[A-Z]\w*\+|\[|\(\))')

CLASSES = {      # (file, function) -> class; '*' matches every function of the file
    ('backend/data_preparation.py', 'data_block_norms'): 'dissolves: K6 split',
    ('backend/data_preparation.py', 'rescale_coordinates'): 'dissolves: K6 split',
    ('backend/data_preparation.py', 'rescale_direction'): 'dissolves: K6 split',
    ('backend/jets.py', 'derivatives_to_taylor'): 'dissolves: K6 split',
    ('backend/jets.py', 'taylor_to_derivatives'): 'dissolves: K6 split',
    ('fitting.py', 'rescale_coordinates'): 'dissolves: K6 split',
    ('backend/sampling_definitions.py', '*'): 'remains: dense reference (exempt from G3)',
    ('backend/sampling_steps.py', '*'): 'remains: engine (exempt from G3)',
    ('backend/sampling_variables.py', '*'): 'remains: engine (exempt from G3)',
    ('backend/fitting.py', 'LeastSquaresBatch'): 'remains: the batch (sanctioned generic)',
    ('fitting.py', 'LeastSquaresBatch'): 'remains: the batch (sanctioned generic)',
    ('backend/jets.py', '_apply_pair'): 'remains: private core or reader',
    ('backend/jets.py', '_metric'): 'remains: private core or reader',
    ('backend/jets.py', '_prepare_derivative_data'): 'remains: private core or reader',
    ('backend/jets.py', '_read_block_weight'): 'remains: private core or reader',
    ('backend/jets.py', '_scale_slots'): 'remains: private core or reader',
    ('backend/packing.py', '_check_against_z'): 'remains: private core or reader',
    ('backend/data_preparation.py', 'equalizing_weight'): 'remains: kind-free by ruling',
    ('backend/jets.py', 'derivative_block_weight_to_taylor'): 'remains: kind-free by ruling',
}


def _key(path, line, name):
    return path.replace('t3toolbox/', ''), line, name


def main():
    rows = [json.loads(s) for s in open(os.path.join(SURVEY, 'signature_corpus.jsonl'))]
    rows = [r for r in rows if not (r['kind'] == 'param' and r['name'] in ('self', 'cls'))]
    hits = [r for r in rows if r['comment'] and RX.search(r['comment'])]
    lint = [json.loads(s) for s in open(os.path.join(SURVEY, 'F_comment_lint.jsonl'))]
    kind_alts = {_key(f['file'], f['line'], f['name']) for f in lint if 'kind_alts' in (f['rules'] or [])}
    groups = collections.defaultdict(list)
    for r in hits:
        path, line, name = _key(r['file'], r['line'], r['name'])
        function = r['qualname'].split('.')[0]
        cls = CLASSES.get((path, function)) or CLASSES.get((path, '*')) or 'UNCLASSED'
        groups[(cls, path, function)].append((line, name, (path, line, name) in kind_alts))
    print('comments: %d; of them under kind_alts: %d; kind_alts rows not in the set: %d'
          % (len(hits), sum(f for g in groups.values() for _, _, f in g),
             len(kind_alts - {_key(r['file'], r['line'], r['name']) for r in hits})))
    by_class = collections.Counter()
    by_class_f = collections.Counter()
    for (cls, path, function), items in sorted(groups.items()):
        by_class[cls] += len(items)
        by_class_f[cls] += sum(f for _, _, f in items)
        print('%-45s %-34s %-28s %3d (%d kind_alts)  %s'
              % (cls, path, function, len(items), sum(f for _, _, f in items),
                 ', '.join('%s:%d' % (n, l) for l, n, _ in items)))
    print()
    for cls in sorted(by_class):
        print('%-45s %3d of 124   %3d of 107' % (cls, by_class[cls], by_class_f[cls]))


if __name__ == '__main__':
    main()
