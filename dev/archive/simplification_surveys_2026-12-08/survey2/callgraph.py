"""Helper fragmentation in t3toolbox: for each public entry, the library functions it reaches and how deep."""
import ast, os, csv, collections, sys
ROOT = '/home/nick/repos/T3Toolbox/t3toolbox'
mods = {}
for dp, dn, fn in os.walk(ROOT):
    for f in fn:
        if f.endswith('.py'):
            p = os.path.join(dp, f)
            name = 't3toolbox.' + os.path.relpath(p, ROOT)[:-3].replace('/', '.')
            mods[name] = (p, ast.parse(open(p).read()))
defs = {}            # (module, qualname) -> node
modfuncs = collections.defaultdict(dict)   # module -> {name: qual}
classmeth = collections.defaultdict(dict)  # (module, class) -> {meth: qual}
nested = collections.defaultdict(list)     # qual key -> nested function quals
for m, (p, tree) in mods.items():
    def walk(node, prefix, cls, parentkey):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = prefix + ch.name
                defs[(m, q)] = ch
                if prefix == '': modfuncs[m][ch.name] = q
                elif cls and prefix == cls + '.': classmeth[(m, cls)][ch.name] = q
                if parentkey: nested[parentkey].append((m, q))
                walk(ch, q + '.<locals>.', cls, (m, q))
            elif isinstance(ch, ast.ClassDef):
                walk(ch, ch.name + '.', ch.name, None)
    walk(tree, '', None, None)
# imports per module
imp_alias = {}; imp_names = {}; star = collections.defaultdict(list)
for m, (p, tree) in mods.items():
    al = {}; nm = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.startswith('t3toolbox'): al[a.asname or a.name.split('.')[-1]] = a.name
        elif isinstance(n, ast.ImportFrom) and n.module and n.module.startswith('t3toolbox'):
            for a in n.names:
                if a.name == '*': star[m].append(n.module)
                elif n.module + '.' + a.name in mods: al[a.asname or a.name] = n.module + '.' + a.name
                else: nm[a.asname or a.name] = (n.module, a.name)
    imp_alias[m] = al; imp_names[m] = nm
def resolve(m, cls, call):
    f = call.func
    if isinstance(f, ast.Name):
        if f.id in modfuncs[m]: return (m, modfuncs[m][f.id])
        if f.id in imp_names[m]:
            mm, nn = imp_names[m][f.id]
            if nn in modfuncs.get(mm, {}): return (mm, modfuncs[mm][nn])
        for s in star[m]:
            if f.id in modfuncs.get(s, {}): return (s, modfuncs[s][f.id])
    elif isinstance(f, ast.Attribute):
        if isinstance(f.value, ast.Name):
            if f.value.id in ('self', 'cls') and cls and f.attr in classmeth[(m, cls)]: return (m, classmeth[(m, cls)][f.attr])
            mm = imp_alias[m].get(f.value.id)
            if mm and f.attr in modfuncs.get(mm, {}): return (mm, modfuncs[mm][f.attr])
    return None
edges = collections.defaultdict(set)
for (m, q), node in defs.items():
    cls = q.split('.')[0] if (m, q.split('.')[0]) in classmeth else None
    own_nested = {k for k in nested[(m, q)]}
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            r = resolve(m, cls, n)
            if r and r != (m, q): edges[(m, q)].add(r)
    for k in own_nested: edges[(m, q)].add(k)       # a nested def is part of reading its parent
callers = collections.defaultdict(set)
for k, vs in edges.items():
    for v in vs: callers[v].add(k)
UTIL = {'get_backend', 'tree_contains_jax', 'is_ndarray', 'to_jax', 'contract', 'jet_contract', 'xscan', 'xmap', 'jax_or_warn', 'is_jax_ndarray', 'is_numpy_ndarray', 'prefix_mask'}
def private(k): return any(p.startswith('_') and not p.startswith('__') for p in k[1].replace('.<locals>', '').split('.')) or '<locals>' in k[1]
def reach(k):
    seen = {}; stack = [(k, 0)]
    while stack:
        cur, d = stack.pop()
        for v in edges.get(cur, ()):
            if v[1].split('.')[-1] in UTIL: continue
            if v not in seen or seen[v] > d + 1:
                seen[v] = d + 1; stack.append((v, d + 1))
    return seen
def depth(k, memo={}, path=frozenset()):
    if k in memo: return memo[k]
    best = 0
    for v in edges.get(k, ()):
        if v in path or v[1].split('.')[-1] in UTIL: continue
        best = max(best, 1 + depth(v, memo, path | {k}))
    memo[k] = best; return best
sys.setrecursionlimit(10000)
rows = []
for k, node in defs.items():
    if private(k): continue
    r = reach(k)
    priv = [v for v in r if private(v)]
    rows.append(dict(module=k[0].replace('t3toolbox.', ''), name=k[1], line=node.lineno, own_lines=node.end_lineno - node.lineno + 1,
                     reached=len(r), private_reached=len(priv), modules_touched=len({v[0] for v in r} | {k[0]}), depth=depth(k)))
rows.sort(key=lambda r: (-r['private_reached'], -r['depth']))
with open('entry_fragmentation.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# per-helper table
hrows = []
for k, node in defs.items():
    if not private(k): continue
    code = sum(1 for ln in open(mods[k[0]][0]).read().split('\n')[node.lineno - 1:node.end_lineno] if ln.strip() and not ln.strip().startswith('#'))
    hrows.append(dict(module=k[0].replace('t3toolbox.', ''), name=k[1], line=node.lineno, lines=node.end_lineno - node.lineno + 1,
                      n_callers=len(callers[k]), callers=';'.join(sorted(c[1] for c in callers[k]))[:200], calls_out=len(edges.get(k, ()))))
with open('helpers.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(hrows[0])); w.writeheader(); w.writerows(hrows)
agg = collections.defaultdict(collections.Counter)
for h in hrows:
    a = agg[h['module']]; a['helpers'] += 1; a['single'] += h['n_callers'] == 1; a['zero'] += h['n_callers'] == 0; a['nested'] += '<locals>' in h['name']
pub = collections.Counter(r['module'] for r in rows)
print(f"{'module':50s} {'public':>6s} {'helpers':>7s} {'1-caller':>8s} {'0-caller*':>9s} {'nested':>6s} {'max depth':>9s}")
md = collections.defaultdict(int)
for r in rows: md[r['module']] = max(md[r['module']], r['depth'])
for m in sorted(agg, key=lambda m: -agg[m]['helpers']):
    a = agg[m]; print(f"{m:50s} {pub[m]:6d} {a['helpers']:7d} {a['single']:8d} {a['zero']:9d} {a['nested']:6d} {md[m]:9d}")
print('\nTop 30 public entries by private helpers reached:')
for r in rows[:30]: print(f"  {r['module']}:{r['line']:<5d} {r['name'][:48]:48s} private={r['private_reached']:3d} reached={r['reached']:3d} modules={r['modules_touched']:2d} depth={r['depth']}")
