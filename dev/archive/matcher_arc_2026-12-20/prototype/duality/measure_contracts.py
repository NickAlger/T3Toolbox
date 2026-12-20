"""Level (a), coverage: of every contract(...) / jet_contract(...) call in t3toolbox/, how many have operands whose
arrow types could be recovered from NAMES alone, and is there a library-wide letter convention for the legs?

An operand is classed by its expression:

- ``frame``    a frame store or a direction by its letter: D, U, L, R, V, H, D_dot, L_dot, Vc, Hc (maybe indexed, maybe
               with a layout suffix such as ``V_KCio``); its legs are in arrows.CORES;
- ``variable`` a sampling variable of the naming grammar (``mu_PWCa``, ``nu_L``, ``eta_D_dot`` ...), or w / z / r / Jp;
               its leg is given by its name, up to the basis of a basis-polymorphic step parameter (below);
- ``generic``  a step parameter that names a ROLE, not a store: ``G_Caib`` (any TT core), ``B_Cio`` (any Tucker core),
               ``top_PWCi``: the type comes only from what the graph binds to it;
- ``untyped``  anything else (``z_tucker[ii]``, ``ZL[ii]``, ``lift_factors.tucker_pinvs[ii]``, ``tt_cores[ii]`` ...).

    python measure_contracts.py      # writes measure_contracts.out.txt
"""
import ast
import collections
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, HERE)
import arrows as A                                  # noqa: E402

FRAME = set(A.CORES)
VARIABLE_STEMS = set(A.LETTERS) | {'w', 'w_tilde', 'z', 'r', 'y', 'Jp', 'index'}
GENERIC = re.compile(r'^(G|B|G_up|G_left|G_right|G_dot|B_dot|top|H|V)(_[A-Za-z]+)?$')
SUFFIX = re.compile(r'_[A-Z]*[a-z]*$')


def stem(expr):
    node = expr
    while isinstance(node, ast.Subscript):
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return node.id


def classify(expr):
    name = stem(expr)
    if name is None:
        return 'untyped'
    parts = name.split('_')
    # drop a trailing layout suffix (all of [PWKCd] then lowercase legs), e.g. mu_tilde_PWKCa -> mu_tilde
    if len(parts) > 1 and (re.fullmatch(r'[PWKCd]+[a-z]*', parts[-1]) or re.fullmatch(r'[abio]{1,3}', parts[-1])):
        base = '_'.join(parts[:-1])
    else:
        base = name
    if base in FRAME:
        return 'frame'
    if base in ('G', 'B', 'G_up', 'G_left', 'G_right', 'G_dot', 'B_dot', 'top'):
        return 'generic'
    letter = base.split('_')[0]
    if letter in A.LETTERS or base in VARIABLE_STEMS:
        return 'variable'
    return 'untyped'


def calls(path):
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)
    out = []
    stack = []

    class V(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            stack.append(node.name)
            self.generic_visit(node)
            stack.pop()

        def visit_Call(self, node):
            f = node.func
            nm = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else None)
            if nm in ('contract', 'jet_contract') and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                ops = node.args[1:]
                out.append(dict(file=os.path.relpath(path, REPO), line=node.lineno, func='.'.join(stack), fn=nm,
                                string=node.args[0].value,
                                operands=[ast.unparse(o) for o in ops], classes=[classify(o) for o in ops]))
            self.generic_visit(node)
    V().visit(tree)
    return out


def legs_by_slot(string):
    '''(letter, operand arity, position) for every lowercase leg letter of every input operand.'''
    ins = string.split('->')[0].split(',')
    for sub in ins:
        letters = [c for c in sub if c.islower() and c != 'd']
        for k, c in enumerate(letters):
            yield c, len(letters), k


def main():
    files = []
    for dp, dn, fn in os.walk(os.path.join(REPO, 't3toolbox')):
        dn[:] = sorted(d for d in dn if d != '__pycache__')
        files += [os.path.join(dp, f) for f in sorted(fn) if f.endswith('.py')]
    sites = [c for f in files for c in calls(f)]
    buf = io.StringIO()
    w = lambda *a: print(*a, file=buf)
    strings = collections.OrderedDict()
    for s in sites:
        strings.setdefault(s['string'], []).append(s)
    w('# measure_contracts.py: contract / jet_contract calls with a literal string in t3toolbox/ (tree as it is)\n')
    w('call sites: %d; distinct strings: %d' % (len(sites), len(strings)))
    per_file = collections.Counter(s['file'] for s in sites)
    w('by file: ' + ', '.join('%s %d' % (f.split('/')[-1], n) for f, n in per_file.most_common()))

    def status(cl):
        if all(c in ('frame', 'variable') for c in cl):
            return 'by name'
        if all(c in ('frame', 'variable', 'generic') for c in cl):
            return 'by name + graph binding'
        if any(c in ('frame', 'variable', 'generic') for c in cl):
            return 'partly'
        return 'no name types'
    site_status = collections.Counter(status(s['classes']) for s in sites)
    w('\n## operand types recoverable from names, per call site')
    for k in ('by name', 'by name + graph binding', 'partly', 'no name types'):
        w('  %-26s %3d sites' % (k, site_status[k]))
    str_status = collections.Counter()
    for st, ss in strings.items():
        kinds = {status(s['classes']) for s in ss}
        best = min(kinds, key=['by name', 'by name + graph binding', 'partly', 'no name types'].index)
        str_status[best] += 1
    w('per distinct string (its best call site):')
    for k in ('by name', 'by name + graph binding', 'partly', 'no name types'):
        w('  %-26s %3d strings' % (k, str_status[k]))
    w('\nby file and status:')
    tab = collections.defaultdict(collections.Counter)
    for s in sites:
        tab[s['file'].split('/')[-1]][status(s['classes'])] += 1
    for f, c in sorted(tab.items(), key=lambda kv: -sum(kv[1].values())):
        w('  %-26s %s' % (f, dict(c)))
    w('\noperand classes over all operands: %s' % dict(collections.Counter(c for s in sites for c in s['classes'])))

    w('\n## is there a library-wide letter convention? each letter -> the (arity, position) slots it fills')
    slots = collections.defaultdict(collections.Counter)
    files_of = collections.defaultdict(set)
    for s in sites:
        for c, n, k in legs_by_slot(s['string']):
            slots[c][(n, k)] += 1
            files_of[c].add(s['file'].split('/')[-1])
    for c in sorted(slots):
        w('  %s: %s   files: %s' % (c, ', '.join('%d-leg pos %d x%d' % (n, k, m) for (n, k), m in
                                                sorted(slots[c].items())), ', '.join(sorted(files_of[c]))))
    eng = [s for s in sites if s['file'].endswith('sampling_steps.py')]
    conv = {'a': ('bond', 3, 0), 'b': ('bond', 3, 2), 'i': ('tucker',), 'o': ('mode',)}
    bad = []
    for s in eng:
        for sub, op, cl in zip(s['string'].split('->')[0].split(','), s['operands'], s['classes']):
            letters = [c for c in sub if c.islower()]
            if len(letters) == 3 and letters != ['a', 'i', 'b']:
                bad.append((s['line'], sub, op))
            if len(letters) == 2 and letters != ['i', 'o']:
                bad.append((s['line'], sub, op))
            if len(letters) == 1:
                fam = {'a': 'bond', 'b': 'bond', 'i': 'tucker', 'o': 'mode'}.get(letters[0])
                opfam = {'mu': 'bond', 'nu': 'bond', 'xi': 'tucker', 'eta': 'tucker', 'top': 'tucker', 'w': 'mode'}.get(
                    op.split('_')[0])
                if fam != opfam:
                    bad.append((s['line'], sub, op))
    w('\nsampling_steps.py: %d sites; the convention a,b = bonds (TT pos 0, 2), i = Tucker edge, o = mode edge, '
      'checked against the operand names (letter family of mu/nu/xi/eta/w, TT legs aib, Tucker legs io): %d '
      'exceptions %s' % (len(eng), len(bad), bad[:5]))
    w('\n## every site, with its operand classes')
    for s in sites:
        w('%s:%d %s %s %r  %s' % (s['file'].split('/')[-1], s['line'], s['func'], s['fn'], s['string'],
                                   ' '.join('%s:%s' % (o, c[0]) for o, c in zip(s['operands'], s['classes']))))
    text = buf.getvalue()
    open(os.path.join(HERE, 'measure_contracts.out.txt'), 'w').write(text)
    print(text[:text.index('## every site')])


if __name__ == '__main__':
    main()
