import ast, re, textwrap
TYPE = ['typ.Sequence[typ.Union[', 'NDArray,', 'numbers.Integral,', 'typ.Sequence]],']
def comment_lines(text, width):
    first = textwrap.wrap(text, width)
    rest = textwrap.wrap(' '.join(first[1:]), width - 2) if len(first) > 1 else []
    return [first[0]] + rest
def rewrite(sig):
    lines = sig.split('\n')
    i = next(k for k, l in enumerate(lines) if re.match(r'^\s*index:\s', l))
    l = lines[i]
    m = re.match(r'^(\s*index:\s*)', l); tcol = len(m.group(1)); ccol = l.index('#')
    need = tcol + len(TYPE[0]) + 2
    shift = max(0, need - ccol)
    if shift:   # move the comment column of every line that had it
        lines = [x[:ccol] + ' ' * shift + x[ccol:] if len(x) > ccol and x[ccol] == '#' and x[:ccol].strip() != '' or
                 (len(x) > ccol and x[ccol] == '#' and x[:ccol].strip() == '') else x for x in lines]
        ccol += shift
    old = l[l.index('#') + 1:].strip()
    grid = ' the grid points,' if 'grid points' in old else (', good:' if old.endswith('good') else '')
    head = 'index^d, good:' if grid == ', good:' else 'index^d:' + grid
    text = (head + ' len=d, elm_shape=W, an integer dtype (not bool), one W exactly (not broadcast); a member is an '
            'array, an integer or a (nested) list of integers')
    cs = comment_lines(text, 120 - ccol - 2)
    ts = [m.group(1) + TYPE[0]] + [' ' * (tcol + 4) + t for t in TYPE[1:]]
    n = max(len(ts), len(cs)); ts += [''] * (n - len(ts)); cs += [''] * (n - len(cs))
    new = [(t.ljust(ccol) + ('# ' if k == 0 else '#   ') + c) if c else t for k, (t, c) in enumerate(zip(ts, cs))]
    lines[i:i + 1] = new
    return '\n'.join(lines), shift
want = {'backend/entries.py': None, 'backend/jets.py': {'index_to_one_hot'},
        'backend/packing.py': {'pack_index', 'check_index', 'check_entries_data', 'check_entries_full_weight'},
        'tucker_tensor_train.py': {'entries', 'entries_ambient_transpose', 'entries_corewise_transpose',
                                   'entries_corewise_tangent', 'entries_corewise_hessian'},
        'manifold.py': {'entries', 'entries_transpose'}}
for f, names in want.items():
    src = open(f).read().split('\n'); t = ast.parse('\n'.join(src))
    for n in ast.walk(t):
        if isinstance(n, ast.FunctionDef) and (names is None or n.name in names) and any(a.arg == 'index' for a in n.args.args):
            if f == 'manifold.py' and n.lineno < 800: continue
            sig = '\n'.join(src[n.lineno - 1:n.body[0].lineno - 1])
            new, shift = rewrite(sig)
            print('#### `%s:%d` `%s`%s' % (f, n.lineno, n.name, ' (the comment column moved %d to the right for the whole signature)' % shift if shift else ''))
            print('```text'); print(new); print('```')
            assert all(len(x) <= 120 for x in new.split('\n')), (f, n.name)
