# signatures (parameters, returns) that can hold arrays or integer tuples and state no Spec
import ast,sys
for p in sys.argv[1:]:
    src=open(p).read(); t=ast.parse(src)
    def walk(node,owner=''):
        for n in ast.iter_child_nodes(node):
            if isinstance(n,ast.ClassDef): walk(n,n.name+'.')
            elif isinstance(n,ast.FunctionDef):
                for a in n.args.args+n.args.kwonlyargs+[type('r',(),{'arg':'->','annotation':n.returns})]:
                    if a.annotation is None:
                        if a.arg not in('self','cls'): print(f'{n.lineno:5d} {owner}{n.name}  {a.arg}: (none)')
                        continue
                    s=ast.unparse(a.annotation)
                    if 'Spec(' in s: continue
                    if any(w in s for w in('NDArray','Sequence','Tuple[','Any')): print(f'{n.lineno:5d} {owner}{n.name}  {a.arg}: {s}')
    walk(t)
