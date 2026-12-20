"""Per-function size metrics for t3toolbox: docstring lines, code lines, validation-ish lines."""
import ast, sys, os, io, tokenize, csv, collections
ROOT = '/home/nick/repos/T3Toolbox/t3toolbox'
rows = []
def code_lines(src_lines, node, doc_end):
    """non-blank, non-comment lines of the body after the docstring."""
    start = (doc_end + 1) if doc_end else node.body[0].lineno
    n = 0
    for ln in range(start, node.end_lineno + 1):
        s = src_lines[ln - 1].strip()
        if s and not s.startswith('#'):
            n += 1
    return n
VALID = ('raise ', 'require_', 'check_', 'assert ', 'validate', 'isinstance(', 'ValueError', 'TypeError')
for dp, dn, fn in os.walk(ROOT):
    for f in fn:
        if not f.endswith('.py'): continue
        path = os.path.join(dp, f)
        src = open(path).read()
        lines = src.split('\n')
        tree = ast.parse(src)
        mod = os.path.relpath(path, ROOT)
        def visit(node, prefix, depth):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    doc_end = None
                    if ch.body and isinstance(ch.body[0], ast.Expr) and isinstance(getattr(ch.body[0], 'value', None), ast.Constant) and isinstance(ch.body[0].value.value, str):
                        doc_end = ch.body[0].end_lineno
                        doc_lines = ch.body[0].end_lineno - ch.body[0].lineno + 1
                        body_first = ch.body[0].lineno
                    else:
                        doc_lines = 0
                        body_first = ch.body[0].lineno
                    sig_lines = body_first - ch.lineno
                    cl = code_lines(lines, ch, doc_end) if (doc_end is None or len(ch.body) > 1) else 0
                    start = (doc_end + 1) if doc_end else ch.body[0].lineno
                    vl = sum(1 for ln in range(start, ch.end_lineno + 1) if any(v in lines[ln-1] for v in VALID) and not lines[ln-1].strip().startswith('#'))
                    nstmts = len(ch.body) - (1 if doc_end else 0)
                    name = prefix + ch.name
                    public = not any(p.startswith('_') and not p.startswith('__') for p in name.split('.'))
                    decos = [ast.unparse(d) for d in ch.decorator_list]
                    rows.append(dict(module=mod, name=name, line=ch.lineno, total=ch.end_lineno - ch.lineno + 1,
                                     sig=sig_lines, doc=doc_lines, code=cl, valid=vl, stmts=nstmts, public=public, nested=depth > 0 and not prefix.endswith('.') , decos=';'.join(decos)))
                    visit(ch, name + '.<locals>.', depth + 1)
                elif isinstance(ch, ast.ClassDef):
                    visit(ch, prefix + ch.name + '.', depth)
        visit(tree, '', 0)
with open('functions.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
# module summary
agg = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    if '<locals>' in r['name']: continue
    a = agg[r['module']]
    a['n'] += 1; a['pub'] += r['public']; a['doc'] += r['doc']; a['code'] += r['code']; a['sig'] += r['sig']; a['valid'] += r['valid']
    a['tiny'] += (r['code'] <= 3); a['tinypub'] += (r['code'] <= 3 and r['public'])
print(f"{'module':52s} {'defs':>5s} {'pub':>4s} {'doc':>6s} {'sig':>5s} {'code':>6s} {'valid':>5s} {'<=3':>4s} {'pub<=3':>6s}")
tot = collections.Counter()
for m in sorted(agg):
    a = agg[m]; tot.update(a)
    print(f"{m:52s} {a['n']:5d} {a['pub']:4d} {a['doc']:6d} {a['sig']:5d} {a['code']:6d} {a['valid']:5d} {a['tiny']:4d} {a['tinypub']:6d}")
print(f"{'TOTAL':52s} {tot['n']:5d} {tot['pub']:4d} {tot['doc']:6d} {tot['sig']:5d} {tot['code']:6d} {tot['valid']:5d} {tot['tiny']:4d} {tot['tinypub']:6d}")
