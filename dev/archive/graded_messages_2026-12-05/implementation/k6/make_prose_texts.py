"""Print, as markdown, the signature and docstring of each public function K6 writes, verbatim from a tree (the
prototype), so that k6/prose_edits.md carries exactly the texts whose doctests were run.

Usage: python -B make_prose_texts.py ROOT > texts.md
"""
import ast
import sys

ROOT = sys.argv[1]
FUNCTIONS = [
    ('t3toolbox/backend/jets.py', ['_is_packed_vectors', '_require_ragged', '_require_probe_data', '_require_one_array',
                                   '_require_same_count',
                                   '_factorial_scaled', 'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor',
                                   'probe_taylor_to_derivatives', 'apply_taylor_to_derivatives']),
    ('t3toolbox/backend/data_preparation.py', ['_read_lengths', '_read_direction_order', 'probe_data_block_norms', 'apply_data_block_norms',
                                               'entries_data_block_norms', 'probe_rescale_direction',
                                               'apply_rescale_direction', 'probe_rescale_coordinates',
                                               'apply_rescale_coordinates']),
    ('t3toolbox/fitting.py', ['probe_rescale_coordinates', 'apply_rescale_coordinates']),
]

for path, names in FUNCTIONS:
    source = open(ROOT + '/' + path).read()
    lines = source.splitlines()
    tree = ast.parse(source)
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in names:
        node = defs[name]
        text = '\n'.join(lines[node.lineno - 1:node.end_lineno])
        print('#### `%s.%s`\n' % (path.replace('t3toolbox/', '').replace('.py', '').replace('/', '.'), name))
        print('```python')
        print(text)
        print('```\n')
