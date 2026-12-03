"""The import edges of t3toolbox (every `import` / `from ... import` anywhere in a module, `ast.walk`), on two trees;
prints the edges added and removed.

    python3 import_graph.py OLD_ROOT NEW_ROOT
"""
import ast
import pathlib
import sys


def edges(root):
    root = pathlib.Path(root)
    out = set()
    for p in (root / 't3toolbox').rglob('*.py'):
        mod = '.'.join(p.relative_to(root).with_suffix('').parts).removesuffix('.__init__')
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Import):
                out |= {(mod, a.name) for a in n.names if a.name.startswith('t3toolbox')}
            elif isinstance(n, ast.ImportFrom) and n.module and n.module.startswith('t3toolbox'):
                out.add((mod, n.module))
    return out


old, new = edges(sys.argv[1]), edges(sys.argv[2])
print('edges: %d -> %d' % (len(old), len(new)))
print('added:'), [print('  ', e) for e in sorted(new - old)]
print('removed:'), [print('  ', e) for e in sorted(old - new)]
