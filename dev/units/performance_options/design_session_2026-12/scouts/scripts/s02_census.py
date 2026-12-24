"""Scout 02: census of the contraction strings in the library (AST scan; read-only)."""
import ast, collections, pathlib

ROOT = pathlib.Path('<the repository>/t3toolbox')
rows = []          # (file, lineno, func, string or None, n_operands_in_string)
for path in sorted(ROOT.rglob('*.py')):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
        if name not in ('contract', 'jet_contract'):
            continue
        arg = node.args[0] if node.args else None
        lit = arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else None
        kw = sorted(k.arg for k in node.keywords if k.arg)
        rows.append((str(path.relative_to(ROOT)), node.lineno, name, lit, kw))

by_file = collections.defaultdict(list)
for r in rows:
    by_file[r[0]].append(r)

print('file | func | calls | literal | non-literal | distinct strings | max operands')
for file, rs in by_file.items():
    for func in ('contract', 'jet_contract'):
        sub = [r for r in rs if r[2] == func]
        if not sub:
            continue
        lits = [r[3].replace(' ', '') for r in sub if r[3] is not None]
        nonlit = [r for r in sub if r[3] is None]
        maxops = max((s.split('->')[0].count(',') + 1 for s in lits), default=0)
        print(f'{file} | {func} | {len(sub)} | {len(lits)} | {len(nonlit)} | {len(set(lits))} | {maxops}')
        for r in nonlit:
            print('     non-literal at line', r[1])

print()
for folder in ('backend/sampling', ''):
    for func in ('contract', 'jet_contract'):
        lits = [r[3].replace(' ', '') for r in rows if r[0].startswith(folder) and r[2] == func and r[3] is not None]
        hist = collections.Counter(s.split('->')[0].count(',') + 1 for s in set(lits))
        print(f'[{folder or "whole library"}] {func}: {len(lits)} literal calls, {len(set(lits))} distinct; '
              f'distinct by operand count: {dict(sorted(hist.items()))}')

# the jet_contract strings of the engine: with and without the ~ marks; by kind
steps = [r[3] for r in rows if r[0] == 'backend/sampling/sampling_steps.py' and r[2] == 'jet_contract']
d = set(steps); d_unmarked = set(s.replace('~', '') for s in steps)
print('\nsampling_steps.py jet_contract: calls', len(steps), 'distinct', len(d), 'distinct ignoring ~', len(d_unmarked))
def kind(s):
    lhs, out = s.replace('~', '').split('->')
    jets = sum('P' in t for t in lhs.split(','))
    nops = lhs.count(',') + 1
    k = 'ride' if ('P' in out and jets == 1) else ('product' if 'P' in out else 'readout')
    return (k, nops, jets)
print('distinct (ignoring ~) by (kind, n operands, n jet operands):')
for key, n in sorted(collections.Counter(kind(s) for s in d_unmarked).items()):
    print('   ', key, n)
kws = collections.Counter(tuple(r[4]) for r in rows)
print('\nkeyword sets used at the call sites:', dict(kws))
print('\n3-operand jet_contract strings (distinct, ignoring ~):')
for s in sorted(s for s in d_unmarked if s.count(',') == 2):
    print('   ', s)
print('\nnon-sampling contract strings with >= 4 operands:')
for r in rows:
    if r[3] and r[3].split('->')[0].count(',') >= 3:
        print('   ', r[0], r[1], r[3])
