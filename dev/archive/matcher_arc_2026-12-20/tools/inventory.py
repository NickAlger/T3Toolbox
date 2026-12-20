"""AST inventory of validation sites in t3toolbox/. Usage: python inventory.py [--dump]  (read-only)."""
import ast, sys, os, re, collections, json
ROOT = '/home/nick/repos/T3Toolbox/t3toolbox'
HELPER_RE = re.compile(r'^(validate|check_\w*|_check\w*|_require\w*|_read_\w*|require|_is_member|_index_member|_ragged_refusal_end|_form|form_of|assert_\w*|_assert\w*|_validate\w*|_guard\w*|\w*_guard|_mask_guard\w*|_host_mask\w*|checks_active)$')
def name_of(f):
    if isinstance(f, ast.Name): return f.id
    if isinstance(f, ast.Attribute): return f.attr
    return None
def exc_name(node):
    e = node.exc
    if e is None: return 're-raise'
    if isinstance(e, ast.Call): e = e.func
    if isinstance(e, ast.Name): return e.id
    if isinstance(e, ast.Attribute): return e.attr
    return '<expr>'
def walk(path):
    src = open(path).read(); tree = ast.parse(src); lines = src.splitlines()
    out = []
    class V(ast.NodeVisitor):
        def __init__(s): s.stack = []; s.ifs = []
        def visit_ClassDef(s, n): s.stack.append(n.name); s.generic_visit(n); s.stack.pop()
        def visit_FunctionDef(s, n): s.stack.append(n.name); s.generic_visit(n); s.stack.pop()
        visit_AsyncFunctionDef = visit_FunctionDef
        def visit_If(s, n):
            s.ifs.append(n); s.generic_visit(n); s.ifs.pop()
        def fn(s): return '.'.join(s.stack)
        def visit_Raise(s, n):
            msg = ''
            if isinstance(n.exc, ast.Call) and n.exc.args:
                try: msg = ast.get_source_segment(src, n.exc.args[0]) or ''
                except Exception: pass
            sp = (s.ifs[-1].end_lineno - s.ifs[-1].lineno + 1) if s.ifs else (n.end_lineno - n.lineno + 1)
            out.append(('raise', exc_name(n), n.lineno, s.fn(), msg, sp)); s.generic_visit(n)
        def visit_Assert(s, n): out.append(('assert', 'AssertionError', n.lineno, s.fn(), '', 1)); s.generic_visit(n)
        def visit_Call(s, n):
            nm = name_of(n.func)
            if nm and HELPER_RE.match(nm) and nm not in ('form_of',):
                out.append(('helper', nm, n.lineno, s.fn(), '', 1))
            s.generic_visit(n)
    V().visit(tree)
    return out
rows = []
for dp, _, fs in os.walk(ROOT):
    for f in sorted(fs):
        if f.endswith('.py'):
            p = os.path.join(dp, f)
            for r in walk(p): rows.append((os.path.relpath(p, '/home/nick/repos/T3Toolbox'),) + r)
if '--dump' in sys.argv:
    json.dump(rows, open('/home/nick/repos/T3Toolbox/dev/validator/tools/inventory.json', 'w'), indent=0)
by_file = collections.defaultdict(collections.Counter)
exc = collections.Counter(); helpers = collections.Counter()
for f, kind, name, ln, fn, msg, sp in rows:
    by_file[f][kind] += 1
    if kind == 'raise': exc[name] += 1
    if kind == 'helper': helpers[name] += 1
print('TOTAL raise=%d assert=%d helper-calls=%d' % tuple(sum(1 for r in rows if r[1] == k) for k in ('raise','assert','helper')))
print('\nPER FILE (raise/assert/helper):')
for f, c in sorted(by_file.items(), key=lambda kv: -(kv[1]['raise']+kv[1]['assert'])):
    print('  %-55s %4d %4d %4d' % (f, c['raise'], c['assert'], c['helper']))
print('\nPER EXCEPTION CLASS:')
for k, v in exc.most_common(): print('  %-25s %d' % (k, v))
print('\nHELPER CALLS (by callee name):')
for k, v in helpers.most_common(40): print('  %-35s %d' % (k, v))
