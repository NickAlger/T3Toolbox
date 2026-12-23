"""Every function with a boundary argument, by what its return says of the legs."""
import ast, glob, collections, re
rows = collections.defaultdict(list)
for f in sorted(glob.glob('t3toolbox/**/*.py', recursive=True)):
    src = open(f).read(); lines = src.split('\n'); tree = ast.parse(src)
    for n in ast.walk(tree):
        if not isinstance(n, ast.FunctionDef): continue
        if any(getattr(d, 'attr', getattr(d, 'id', '')) == 'overload' for d in n.decorator_list): continue
        a = [x.arg for x in n.args.args + n.args.kwonlyargs]
        if not {'left_boundary', 'right_boundary'} & set(a): continue
        ret = '\n'.join(lines[n.returns.lineno-1:n.body[0].lineno-1]) if n.returns else ''
        body = lines[n.returns.lineno-1:n.body[0].lineno-1] if n.returns else []
        com = [l.split('#',1)[1].strip() for l in body if '#' in l]
        legs = any('[(' in l for l in body)
        com = [c for c in com if re.search(r'\[0\]|\[d\]|leg|end|squash|open', c)]
        sq = 'squashed' in ret
        kind = 'legs in brackets' if legs else ('comment: ' + ' '.join(com)[:110]) if com else 'squashed word' if sq else 'nothing said'
        rows[kind].append(f.split('/')[-1][:-3] + '.' + n.name)
for k, v in sorted(rows.items(), key=lambda t: -len(t[1])): print(len(v), '|', k, '|', ', '.join(v[:14 if 'brackets' in k else 60]))
