"""Public functions whose signature carries `#` shape comments but whose body has zero check statements.
Reuses the check-statement predicate of validation_dominated.py. Usage: unvalidated.py [module ...]"""
import ast, sys, re
src0 = open('/home/nick/repos/T3Toolbox/dev/validator/tools/validation_dominated.py').read().split('res=[]')[0]
exec(src0)
mods = sys.argv[1:] or ['backend/probing','backend/apply','backend/entries','backend/tv_operations','backend/t3_linalg','backend/t3_operations','backend/fv_conversions','backend/ut3_operations','backend/utv_operations','backend/ut3_sampling','backend/utv_sampling','backend/ut3_linalg']
tot_pub = tot_unv = 0
for m in mods:
    p = ROOT + '/t3toolbox/' + m + '.py'
    text = open(p).read(); lines = text.splitlines(); tree = ast.parse(text)
    pub = unv = 0; out = []
    for n in tree.body:
        if not isinstance(n, ast.FunctionDef) or n.name.startswith('_'): continue
        body = n.body
        if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant): body = body[1:]
        sig_end = body[0].lineno if body else n.end_lineno
        sig = lines[n.lineno-1: sig_end-1]
        ncomments = sum(1 for l in sig if re.search(r'\)?,?\s*#', l) and not l.strip().startswith('#'))
        if ncomments == 0: continue
        acc = set(); collect(body, acc)
        pub += 1
        if not acc:
            unv += 1; out.append('%s:%d %s (%d shape-comment lines, %d body stmts)' % (m, n.lineno, n.name, ncomments, len(body)))
    tot_pub += pub; tot_unv += unv
    print('== %s: %d public functions with shape comments, %d with NO check' % (m, pub, unv))
    for o in out: print('   ', o)
print('TOTAL: %d with shape comments, %d unchecked' % (tot_pub, tot_unv))
