"""Per-function estimate of input-checking lines vs total body lines. Heuristic; read-only.
Check statement := raise; assert; Expr/Assign whose value is a call to a checking helper
(validate, check_*, _check*, _require*, _read_*, require, ...); an `if`/`for`/`with`/`try` whose
branches contain a raise or an all-check body (whole span counted). Lines counted = non-blank, non-comment
source lines in the span; body total = non-blank/non-comment lines of the function minus the docstring and signature.
Usage: validation_dominated.py [--min-total N]"""
import ast, os, re, sys, collections
ROOT='/home/nick/repos/T3Toolbox'
HELP=re.compile(r'^(validate|check_\w*|_check\w*|_require\w*|_read_\w*|require|assert_\w*|_assert\w*|_validate\w*|require_\w*|_form|_guard\w*)$')
def cname(c):
    f=c.func
    return f.id if isinstance(f,ast.Name) else f.attr if isinstance(f,ast.Attribute) else None
def has_helper_call(n):
    return any(isinstance(x,ast.Call) and cname(x) and HELP.match(cname(x)) for x in ast.walk(n))
def direct_raise(body):
    return any(isinstance(s,ast.Raise) for s in body)
def is_check(s):
    if isinstance(s,(ast.Raise,ast.Assert)): return True
    if isinstance(s,(ast.Expr,ast.Assign,ast.AnnAssign)):
        v=s.value
        return isinstance(v,ast.Call) and cname(v) is not None and bool(HELP.match(cname(v)))
    if isinstance(s,ast.If):
        if direct_raise(s.body) or direct_raise(s.orelse): return True
        allc = all(is_check(t) for t in s.body+s.orelse)
        return allc
    if isinstance(s,(ast.For,ast.While,ast.With)):
        return all(is_check(t) for t in s.body) and len(s.body)>0
    return False
def collect(body, acc):
    for s in body:
        if isinstance(s,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)): continue
        if is_check(s): acc.update(range(s.lineno, s.end_lineno+1)); continue
        for fld in ('body','orelse','finalbody'):
            sub=getattr(s,fld,None)
            if isinstance(sub,list) and sub and isinstance(sub[0],ast.stmt): collect(sub,acc)
        if isinstance(s,ast.Try):
            for h in s.handlers: collect(h.body,acc)
res=[]
for dp,_,fs in os.walk(ROOT+'/t3toolbox'):
    for f in fs:
        if not f.endswith('.py'): continue
        p=os.path.join(dp,f); src=open(p).read(); lines=src.splitlines(); tree=ast.parse(src)
        def code(l): t=lines[l-1].strip(); return t and not t.startswith('#')
        def visit(node,prefix):
            for n in ast.iter_child_nodes(node):
                if isinstance(n,ast.ClassDef): visit(n,prefix+n.name+'.')
                elif isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    body=n.body; st=body[0]
                    if isinstance(st,ast.Expr) and isinstance(st.value,ast.Constant) and isinstance(st.value.value,str): body=body[1:]
                    if not body: continue
                    first=body[0].lineno; last=n.end_lineno
                    total=sum(1 for l in range(first,last+1) if code(l))
                    acc=set(); collect(body,acc)
                    chk=sum(1 for l in acc if code(l))
                    res.append((os.path.relpath(p,ROOT),n.lineno,prefix+n.name,chk,total))
                    visit(n,prefix+n.name+'.')
        visit(tree,'')
mt=10
if '--min-total' in sys.argv: mt=int(sys.argv[sys.argv.index('--min-total')+1])
print('functions scanned: %d; with >=1 check line: %d; check lines overall: %d of %d body lines (%.1f%%)'%(len(res),sum(1 for r in res if r[3]),sum(r[3] for r in res),sum(r[4] for r in res),100*sum(r[3] for r in res)/sum(r[4] for r in res)))
print('\nTOP 20 BY CHECK LINES (nested defs counted separately; outer includes inner raise-ifs only via its own statements)')
print('%-5s %-5s %-6s %s'%('chk','total','ratio','file:line function'))
for f,l,n,c,t in sorted(res,key=lambda r:-r[3])[:20]: print('%-5d %-5d %-6.2f %s:%d %s'%(c,t,c/t,f,l,n))
print('\nTOP 20 BY RATIO (total >= %d)'%mt)
for f,l,n,c,t in sorted([r for r in res if r[4]>=mt],key=lambda r:(-r[3]/r[4],-r[3]))[:20]: print('%-5d %-5d %-6.2f %s:%d %s'%(c,t,c/t,f,l,n))
print('\nFUNCTIONS WITH ratio >= 0.5 and total >= %d: %d'%(mt,sum(1 for r in res if r[4]>=mt and r[3]/r[4]>=0.5)))
print('PER-FILE check lines:')
pf=collections.Counter()
for r in res: pf[r[0]]+=r[3]
for k,v in pf.most_common(12): print('  %-55s %d'%(k,v))
