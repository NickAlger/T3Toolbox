import ast,sys
f=sys.argv[1]; names=sys.argv[2:]
src=open(f).read(); L=src.split('\n')
for n in ast.parse(src).body:
    if isinstance(n,ast.FunctionDef) and n.name in names:
        a=[x for x in n.args.args if x.arg in('frame_data','data','x')][0]
        after=[(x.arg) for x in n.args.args]
        b=n.body[1] if isinstance(n.body[0],ast.Expr) and isinstance(n.body[0].value,ast.Constant) else n.body[0]
        print('\n###',n.name,after,'| param',a.lineno,a.end_lineno); print('\n'.join(L[b.lineno-1:n.end_lineno]))
