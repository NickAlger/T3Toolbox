"""Edit one function body in the scratch copy, ask the tool which tests it selects, sum their baseline times, restore."""
import ast, json, pathlib, subprocess, sys, xml.etree.ElementTree as ET, os
S = '/tmp/claude-1000/s/785933023547/scratchpad/speed/'; TM = S + 'tm/'
base = {}
for tc in ET.parse(S + 'suite_junit.xml').getroot().iter('testcase'):
    cn = tc.get('classname'); k = '%s.py::%s::%s' % (cn.rsplit('.', 1)[0].replace('.', '/'), cn.rsplit('.', 1)[1], tc.get('name'))
    base[k] = max(base.get(k, 0.0), float(tc.get('time') or 0))
TOTAL = sum(base.values())
def select():
    env = dict(os.environ, PYTHONPATH=TM + ':' + S + 'pylib')
    out = subprocess.run([sys.executable, '-m', 'pytest', 'tests/', '-q', '-p', 'no:cacheprovider', '--testmon', '--testmon-nocollect', '--collect-only'],
                         cwd=TM, env=env, capture_output=True, text=True).stdout
    ids = [l.strip() for l in out.splitlines() if '::' in l and not l.startswith(' ')]
    return ids, out.strip().splitlines()[-1]
def edit(path, func, how='body', cls=None):
    p = pathlib.Path(TM + path); src = p.read_text(); tree = ast.parse(src); lines = src.split('\n')
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func]
    if cls: nodes = [f for c in ast.walk(tree) if isinstance(c, ast.ClassDef) and c.name == cls for f in c.body if isinstance(f, ast.FunctionDef) and f.name == func]
    node = nodes[0]; body = node.body
    first = body[1] if (isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], 'value', None), ast.Constant) and isinstance(body[0].value.value, str)) else body[0]
    indent = ' ' * first.col_offset
    if how == 'body': lines.insert(first.lineno - 1, indent + '_testmon_trial = 0')
    if how == 'docstring':
        i = body[0].lineno - 1; lines[i] = lines[i].replace('"""', '"""Trial. ', 1).replace("'''", "'''Trial. ", 1)
    p.write_text('\n'.join(lines)); return src
results = []
for label, path, func, how, cls in json.loads(sys.argv[1]):
    p = pathlib.Path(TM + path); keep = edit(path, func, how, cls)
    try: ids, last = select()
    finally: p.write_text(keep)
    t = sum(base.get(i, 0.0) for i in ids)
    files = len({i.split('::')[0] for i in ids})
    print('%-58s %4d tests in %2d files, %5.1f%% of suite time | %s' % (label, len(ids), files, 100 * t / TOTAL, last[:60]), flush=True)
    results.append({'label': label, 'tests': len(ids), 'files': files, 'share': t / TOTAL, 'ids': ids})
json.dump(results, open(S + 'tm_select_results_%s.json' % sys.argv[2], 'w'))
