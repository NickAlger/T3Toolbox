"""Census of leading-prefix ('...') batch machinery in t3toolbox/. Read-only, ast-based.
Usage: python ellipsis_census.py [repo_root] > ellipsis_census_output.txt
Kinds: einsum (literal subscripts if any), ellipsis_index (x[..., ...]), swapaxes/moveaxis,
reshape_shape_prefix (reshape with .shape[:-k] / [:k]), concat_negaxis (concatenate/stack with axis<0 or axis=-k),
linalg (xnp.linalg.* / svd/qr/solve/...), contract (grouped interpreter calls, for reference)."""
import ast, sys, os, json, collections
root = sys.argv[1] if len(sys.argv) > 1 else '/home/nick/repos/T3Toolbox'
pkg = os.path.join(root, 't3toolbox')
LINALG = {'svd','qr','solve','inv','pinv','norm','cholesky','eigh','eig','lstsq','det','matmul'}
def attr_chain(n):
    out=[]
    while isinstance(n, ast.Attribute): out.append(n.attr); n=n.value
    if isinstance(n, ast.Name): out.append(n.id)
    return list(reversed(out))
def has_ellipsis(n):
    return any(isinstance(x, ast.Constant) and x.value is Ellipsis for x in ast.walk(n))
def lit(n):
    return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None
def neg_axis(call):
    for kw in call.keywords:
        if kw.arg=='axis' and isinstance(kw.value, ast.UnaryOp) and isinstance(kw.value.op, ast.USub): return True
    return False
def has_shape_slice(n):
    for x in ast.walk(n):
        if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Attribute) and x.value.attr=='shape' and isinstance(x.slice, ast.Slice): return True
    return False
TYPEHEADS={'Tuple','tuple','Callable','Sequence','List','Union','Optional','Iterable','Dict','Type','Generator'}
rows=[]
for dp, _, fs in os.walk(pkg):
    for f in sorted(fs):
        if not f.endswith('.py'): continue
        path=os.path.join(dp,f); rel=os.path.relpath(path,root)
        src=open(path).read(); tree=ast.parse(src)
        allnames=set()
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id=='__all__' for t in n.targets):
                try: allnames=set(ast.literal_eval(n.value))
                except Exception: pass
        frontend = os.path.dirname(rel)=='t3toolbox'
        # map node -> (qualname, public)
        scopes=[]
        def visit(body, prefix, cls_public):
            for n in body:
                if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    q=prefix+n.name
                    if prefix=='' : pub = (n.name in allnames) if allnames else (not n.name.startswith('_') and frontend)
                    else: pub = cls_public and not n.name.startswith('_')
                    scopes.append((n,q,pub)); visit(n.body, q+'.', False)
                elif isinstance(n, ast.ClassDef):
                    cp = (not n.name.startswith('_')) and (frontend or n.name in allnames)
                    visit(n.body, n.name+'.', cp)
        visit(tree.body,'',False)
        # innermost scope per line
        def scope_of(node):
            best=None
            for fn,q,pub in scopes:
                if fn.lineno<=node.lineno<=fn.end_lineno:
                    if best is None or fn.lineno>=best[0].lineno: best=(fn,q,pub)
            return best
        for node in ast.walk(tree):
            kind=sub=None
            if isinstance(node, ast.Call):
                ch=attr_chain(node.func); name=ch[-1] if ch else (node.func.id if isinstance(node.func,ast.Name) else '')
                if name=='einsum':
                    kind='einsum'; s=lit(node.args[0]) if node.args else None
                    sub=s
                    if s is not None and '...' not in s: kind='einsum_noellipsis'
                elif name=='contract': kind='contract'; sub=lit(node.args[0]) if node.args else None
                elif name in ('broadcast_shapes','broadcast_to','broadcast_arrays'): kind='broadcast_call'
                elif name in ('swapaxes','moveaxis','transpose') and any(isinstance(a,ast.UnaryOp) for a in ast.walk(node)): kind='swapaxes_neg'
                elif name=='reshape' and has_shape_slice(node): kind='reshape_shape_prefix'
                elif name in ('concatenate','stack','concat') and neg_axis(node): kind='concat_negaxis'
                elif name in LINALG and 'linalg' in ch: kind='linalg'
                elif name in ('svd','qr','pad_safe_svd') and not 'linalg' in ch and False: pass
            elif isinstance(node, ast.Subscript) and has_ellipsis(node.slice) and (attr_chain(node.value) or ['?'])[-1] not in TYPEHEADS: kind='ellipsis_index'
            if kind:
                sc=scope_of(node)
                rows.append(dict(file=rel,func=sc[1] if sc else '<module>',public=bool(sc and sc[2]),line=node.lineno,kind=kind,subs=sub))
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'ellipsis_census.json'),'w'), indent=0)
by=collections.Counter(r['kind'] for r in rows)
print('TOTALS by kind:', dict(by))
print('\nPER FILE (kind counts):')
pf=collections.defaultdict(collections.Counter)
for r in rows: pf[r['file']][r['kind']]+=1
for k in sorted(pf): print(f'  {k}: {dict(pf[k])}')
print('\nPER PUBLIC FUNCTION using ellipsis machinery (einsum with ..., ellipsis_index, swapaxes_neg, reshape_shape_prefix, concat_negaxis, linalg):')
EL={'broadcast_call','einsum','ellipsis_index','swapaxes_neg','reshape_shape_prefix','concat_negaxis','linalg'}
pfn=collections.defaultdict(collections.Counter)
for r in rows:
    if r['kind'] in EL: pfn[(r['file'],r['func'],r['public'])][r['kind']]+=1
for (f,fn,p),c in sorted(pfn.items()):
    if p: print(f'  {f}::{fn}  {dict(c)}')
print('\nPublic functions with ellipsis machinery:', sum(1 for k in pfn if k[2]), ' of all functions with it:', len(pfn))
print('\nALL ROWS (file:line func public kind subscripts):')
for r in rows:
    if r['kind'] in EL|{'einsum_noellipsis'}: print(f"{r['file']}:{r['line']} {r['func']} {'PUB' if r['public'] else 'priv'} {r['kind']} {r['subs'] or ''}")
