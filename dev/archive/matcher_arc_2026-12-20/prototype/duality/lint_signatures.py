"""Level (b): the algebraic types in signature comments, checked against each other. Static; the library is read only.

Three checks.

1. **Transpose pairs.** For a linear map ``f: A -> B`` (its linear argument typed ``A``, its return ``B``) the transpose
   takes ``c: B*`` and returns ``A*``, and shares every other argument with ``f`` at the same type. The two-hole
   (``*_corewise_hessian``) takes ``c: B*`` and the direction ``A`` and returns ``A*``. An inverse pair
   (``*_jet_to_dual_jet`` / ``*_dual_jet_to_jet``) swaps its argument and return types. The data metric maps
   ``Y* -> Y``. The pairs are found by name; the kind's ``Y*`` is ``P⊗V_i*`` (probe), ``P`` (apply), ``ℝ`` (entries),
   and an ambient transpose has no jets (``P = ℝ``).
2. **Engine slots.** A function that hands one of its typed arguments to the engine (``HeldVariables(Jp=c)``,
   ``HeldVariables(r=c)``, ``sampling_variables(..., y=..., variations=...)``) must hand it to a slot of its type; the
   slot types are the engine's own table (``sampling_variables`` module doc, the column "Type").
3. Seeded mistakes, in COPIES of the declarations.

    python lint_signatures.py        # writes lint_signatures.out.txt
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
import corpus                                                     # noqa: E402

ATOM = r'(?:[PVXYE](?:_in_i|_i)?\*?|ℝ|index\^d)'
TYPE = r'%s(?:⊗%s)*' % (ATOM, ATOM)
# where a type may stand: at the start, or after a role ending in ':' (the role may hold parentheses, '=' ...);
# it ends at ',', ';', ':', the end, or ' in ' / ' turned'
TYPE_AT = re.compile(r'(?:^|:\s+)(%s)(?=\s*(?:[,;:]|$)|\s+in\b|\s+turned\b)' % TYPE)
REF_Z = re.compile(r'\bof the type of z\b')


def comment_type(comment):
    '''The algebraic type a comment declares: a string, or None. "of the type of z" is read as Y*.'''
    if not comment:
        return None
    m = TYPE_AT.search(comment)
    if m:
        return m.group(1)
    if REF_Z.search(comment):
        return 'Y*'
    return None


CLOSING_RETURN = re.compile(r'^\s*\):\s*#\s*->\s*(%s)' % TYPE)


def closing_returns(decl):
    '''A def with no return annotation may carry its return type on its closing line, "):  # -> X*: ...". The
    extractor does not read that line; this does, and says which functions it filled.'''
    filled = []
    for q, d in decl.items():
        if d['returns']:
            continue
        name = q.split('.')[-1]
        lines = open(os.path.join(REPO, d['file']), encoding='utf-8').read().splitlines()
        for k, line in enumerate(lines):
            if re.match(r'\s*def %s\(' % re.escape(name), line):
                for j in range(k, min(k + 40, len(lines))):
                    m = CLOSING_RETURN.match(lines[j])
                    if m:
                        d['returns'] = [m.group(1)]
                        filled.append(q)
                        break
                    if lines[j].rstrip().endswith(':') and lines[j].lstrip().startswith(')'):
                        break
                break
    return filled


def declarations(recs):
    '''qualname -> {'file', 'params': {name: type}, 'returns': [type, ...], 'lines': {name: line}}'''
    out = collections.OrderedDict()
    for r in recs:
        q = out.setdefault(r['qualname'], dict(file=r['file'], params={}, returns=[], lines={}, comments={}))
        t = comment_type(r['comment'])
        if r['kind'] == 'param':
            q['params'][r['name']] = t
            q['lines'][r['name']] = r['line']
            q['comments'][r['name']] = r['comment']
        elif r['kind'] == 'return':
            q['returns'].append(t)
            q['lines'].setdefault('->', r['line'])
    return out


# ---- the algebra of the type strings ----------------------------------------------------------------------------
Y_OF = {'probe': ('P⊗V_i*', 'P*⊗V_i'), 'apply': ('P', 'P*'), 'entries': ('ℝ', 'ℝ')}


def dual(t):
    if t is None:
        return None
    if t in ('ℝ', 'index^d'):
        return t
    return '⊗'.join(a[:-1] if a.endswith('*') else (a if a == 'ℝ' else a + '*') for a in t.split('⊗'))


def normal(t, kind, jets=True):
    '''Expand Y / Y* for the kind; drop the jet factor when there are no jets (an ambient transpose).'''
    if t is None:
        return None
    if t == 'Y*':
        t = Y_OF[kind][0]
    elif t == 'Y':
        t = Y_OF[kind][1]
    if not jets:
        atoms = [a for a in t.split('⊗') if not a.startswith('P')]
        t = '⊗'.join(atoms) if atoms else 'ℝ'
    return t


def kind_of(name):
    for k in ('probe', 'apply', 'entries'):
        if k in name:
            return k
    return None


# ---- the pairs, by name -----------------------------------------------------------------------------------------
def pairs(decl):
    '''(label, kind, forward, transpose, linear argument of forward, the forward's A if not declared, jets)'''
    out = []
    names = set(decl)
    for k in ('probe', 'apply', 'entries'):
        for p in ('tv_', 'utv_'):
            out.append(('tangent', k, p + k, p + k + '_transpose', 'variations', None, True))
        for cls in ('T3Tangent.', 'UT3Tangent.'):
            out.append(('tangent', k, cls + k, cls + k + '_transpose', 'self', 'X', True))
        for p in ('t3_', 'ut3_', 'TuckerTensorTrain.', 'UniformTuckerTensorTrain.'):
            out.append(('corewise', k, p + k + '_corewise_tangent', p + k + '_corewise_transpose', 'core_directions',
                        None, True))
            out.append(('two-hole', k, p + k + '_corewise_tangent', p + k + '_corewise_hessian', 'core_directions',
                        None, True))
        out.append(('ambient', k, 'dense_' + k, 't3_%s_ambient_transpose' % k, 'T', None, False))
        out.append(('ambient', k, 'TuckerTensorTrain.' + k, 'TuckerTensorTrain.%s_ambient_transpose' % k, 'self', 'E',
                    False))
        out.append(('inverse', k, '%s_jet_to_dual_jet' % k, '%s_dual_jet_to_jet' % k, 'jet', None, True))
    return [p for p in out if p[2] in names and p[3] in names], [p for p in out if (p[2] in names) != (p[3] in names)]


def check_pair(decl, pair):
    label, kind, f, g, lin, A_hand, jets = pair
    F, G = decl[f], decl[g]
    msgs, unchecked = [], []
    B = normal(F['returns'][0] if F['returns'] else None, kind, jets)
    A = A_hand or F['params'].get(lin)
    if label == 'inverse':
        a_in = normal(F['params'].get('jet'), kind)
        b_out = normal(F['returns'][0] if F['returns'] else None, kind)
        g_in = normal(G['params'].get('dual_jet'), kind)
        g_out = normal(G['returns'][0] if G['returns'] else None, kind)
        for what, want, got in (('g takes f\'s output', b_out, g_in), ('g returns f\'s input', a_in, g_out)):
            if want is None or got is None:
                unchecked.append(what)
            elif want != got:
                msgs.append('%s: %s vs %s' % (what, want, got))
        return msgs, unchecked
    c = normal(G['params'].get('c'), kind, jets)
    if B is None or c is None:
        unchecked.append('c against the forward return (%s, %s)' % (B, c))
    elif c != dual(B):
        msgs.append('c is %s, but the forward returns %s, so c must be %s' % (c, B, dual(B)))
    ret = [t for t in G['returns'] if t is not None]
    if A is None or not ret:
        unchecked.append('return against the forward\'s linear argument (%s, %s)' % (A, ret))
    else:
        for t in ret:
            if normal(t, kind) != dual(A):
                msgs.append('returns %s, but the linear argument is %s, so the result must be %s' % (t, A, dual(A)))
    if label == 'two-hole':
        d = G['params'].get('core_directions')
        if d is not None and A is not None and d != A:
            msgs.append('its direction is %s, the forward\'s is %s' % (d, A))
    for name, t in G['params'].items():
        if name in ('c', 'self', lin) or name not in F['params']:
            continue
        tf = F['params'][name]
        if not jets and tf is not None and t is not None:      # the ambient transpose is of the forward at order ()
            tf, t = normal(tf, kind, False).replace('_in_i', ''), normal(t, kind, False)
        if t is not None and tf is not None and t != tf:
            msgs.append('shared argument %s: %s here, %s in %s' % (name, t, tf, f))
    return msgs, unchecked


def check_metrics(decl):
    out = []
    for q, d in decl.items():
        if q.split('.')[-1] in ('probe_data_metric', 'apply_data_metric', 'entries_data_metric', 'data_metric'):
            r, ret = d['params'].get('r'), (d['returns'][0] if d['returns'] else None)
            ok = r == 'Y*' and ret == 'Y'
            out.append((q, r, ret, ok))
    return out


# ---- 2. the engine slots, by AST over the functions that call the engine ---------------------------------------
ENGINE_SLOTS = {'Jp': 'Y*', 'r': 'Y*', 'z': 'Y*', 'y': 'Y*', 'w_tilde': 'Y', 'variations': 'X', 'core_directions': 'X'}
UNWRAP = ('pack_if_ragged', '_require_packed', 'asarray')


def _arg_name(node):
    while isinstance(node, ast.Call) and node.args:
        f = node.func
        nm = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)
        if nm not in UNWRAP:
            return None
        node = node.args[0]
    return node.id if isinstance(node, ast.Name) else None


def engine_slot_flows(decl, files):
    found = []
    for path in files:
        src = open(path, encoding='utf-8').read()
        rel = os.path.relpath(path, REPO)
        tree = ast.parse(src)
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            q = [k for k, v in decl.items() if v['file'] == rel and k.split('.')[-1] == fn.name]
            params = decl[q[0]]['params'] if q else {}
            kind = kind_of(fn.name)
            for call in ast.walk(fn):
                if not isinstance(call, ast.Call):
                    continue
                f = call.func
                nm = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)
                if nm not in ('HeldVariables', 'sampling_variables'):
                    continue
                for kw in call.keywords:
                    if kw.arg not in ENGINE_SLOTS:
                        continue
                    a = _arg_name(kw.value)
                    if a is None or a not in params:
                        continue
                    have, slot = params[a], ENGINE_SLOTS[kw.arg]
                    if have is None:
                        found.append((rel, call.lineno, fn.name, a, None, kw.arg, slot, 'undeclared'))
                        continue
                    ok = normal(have, kind or 'probe') == normal(slot, kind or 'probe')
                    found.append((rel, call.lineno, fn.name, a, have, kw.arg, slot, 'ok' if ok else 'MISMATCH'))
    return found


def main():
    recs = corpus.extract()
    decl = declarations(recs)
    filled = closing_returns(decl)
    buf = io.StringIO()
    w = lambda *a: print(*a, file=buf)
    w('# lint_signatures.py: the algebraic types of the signature comments, against each other (tree as it is)\n')
    typed = sum(1 for d in decl.values() for t in list(d['params'].values()) + d['returns'] if t)
    w('functions with a comment: %d; typed comments (params + returns, "of the type of z" read as Y*): %d'
      % (len(decl), typed))
    w('return types read off a closing "):  # -> T" line (not where the extractor looks): %s' % ', '.join(
        q for q in filled if any(t for t in decl[q]['returns'])))
    found, half = pairs(decl)
    w('\n## 1. transpose pairs: %d found by name' % len(found))
    n_bad = 0
    for p in found:
        msgs, unchecked = check_pair(decl, p)
        status = 'VIOLATION' if msgs else ('ok' if not unchecked else 'partly unchecked')
        n_bad += bool(msgs)
        w('  %-17s %-8s %s -> %s' % (status, p[0], p[2], p[3]))
        for m in msgs:
            w('      %s' % m)
        for u in unchecked:
            w('      unchecked: %s' % u)
    w('  pairs with one side missing (a forward with no transpose of that name, or the reverse): %d'
      % len(half))
    for p in half:
        w('      %s: %s %s / %s %s' % (p[0], p[2], 'found' if p[2] in decl else 'absent', p[3],
                                      'found' if p[3] in decl else 'absent'))
    w('\n## the data metric: r: Y* -> Y')
    for q, r, ret, ok in check_metrics(decl):
        w('  %-4s %-40s r: %s -> %s' % ('ok' if ok else 'BAD', q, r, ret))

    files = [os.path.join(REPO, 't3toolbox', 'backend', f) for f in
             ('probing.py', 'apply.py', 'entries.py', 'utv_sampling.py', 'ut3_sampling.py', 'fitting.py')]
    flows = engine_slot_flows(decl, files)
    w('\n## 2. arguments handed to engine slots (slot types: the engine\'s table)')
    tally = collections.Counter(f[-1] for f in flows)
    w('  %s' % dict(tally))
    hidden = [f for f in flows if f[-1] == 'ok' and f[5] in ('Jp', 'r') and f[4] in ('ℝ', 'Y')]
    w('  c held in a Y* slot where the kind\'s Y = Y* = ℝ hides it (entries): %d: %s'
      % (len(hidden), ', '.join('%s:%d %s' % (f[0].split('/')[-1], f[1], f[2]) for f in hidden)))
    for f in flows:
        if f[-1] != 'ok':
            w('  %-9s %s:%d %s: %s (%s) into the %s slot (%s)' % (f[-1], f[0].split('/')[-1], f[1], f[2], f[3], f[4],
                                                                 f[5], f[6]))

    # ---- 3. seeded mistakes, in a COPY of the declarations -----------------------------------------------------
    w('\n## 3. seeded mistakes (copies of the declarations)')
    import copy
    seeds = [
        ('tv_probe_transpose declares c: P⊗V_i* (the type of z)', 'tv_probe_transpose', 'c', 'P⊗V_i*'),
        ('t3_apply_corewise_transpose declares c: P (not P*)', 't3_apply_corewise_transpose', 'c', 'P'),
        ('tv_probe_transpose declares its ww without jets', 'tv_probe_transpose', 'ww', 'V_i'),
        ('t3_probe_corewise_hessian declares c: Y* ', 't3_probe_corewise_hessian', 'c', 'Y*'),
        ('the transpose returns X, not X*', 'utv_probe_transpose', '->', 'X'),
    ]
    caught = 0
    for label, q, name, t in seeds:
        d2 = copy.deepcopy(decl)
        if q not in d2:
            w('  SKIPPED %s' % label)
            continue
        if name == '->':
            d2[q]['returns'] = [t]
        else:
            d2[q]['params'][name] = t
        hit = [m for p in pairs(d2)[0] if q in (p[2], p[3]) for m in check_pair(d2, p)[0]]
        caught += bool(hit)
        w('  %s  %-58s %s' % ('caught' if hit else 'MISSED', label, hit[0] if hit else ''))
    w('seeded: %d of %d caught' % (caught, len(seeds)))
    text = buf.getvalue()
    open(os.path.join(HERE, 'lint_signatures.out.txt'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
