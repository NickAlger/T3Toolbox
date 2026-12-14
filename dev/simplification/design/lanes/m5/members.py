import ast, sys
root='/home/nick/repos/T3Toolbox/t3toolbox/'
files=sys.argv[1:]
for f in files:
    src=open(root+f).read(); t=ast.parse(src)
    print('##',f)
    for n in t.body:
        if isinstance(n,(ast.FunctionDef,ast.ClassDef)):
            print(f'{n.lineno}\t{type(n).__name__[:5]}\t{n.name}')
            if isinstance(n,ast.ClassDef):
                for m in n.body:
                    if isinstance(m,ast.FunctionDef):
                        print(f'{m.lineno}\t  meth\t{n.name}.{m.name}')
        elif isinstance(n,(ast.Assign,ast.AnnAssign)):
            tg = n.targets if isinstance(n,ast.Assign) else [n.target]
            for x in tg:
                if isinstance(x,ast.Name): print(f'{n.lineno}\tconst\t{x.id}')
