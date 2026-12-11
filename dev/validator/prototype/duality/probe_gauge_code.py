"""How noisy is the strict arrow rule on the frame/tangent ALGEBRA code (gauge projections, overlaps), as opposed to
the sampling engine? Every ``einsum('...xyz,...', A, B)`` in the tangent/frame modules whose operands are all bare
frame letters (D, U, L, R, V, H) is typed by arrows.CORES and checked twice:

- strict: a summed leg joins one '+' end and one '-' end of the same edge and basis (the engine's rule);
- basis only: the same edge and basis, any signs (a pairing through the edge's identity form is allowed).

    python probe_gauge_code.py       # writes probe_gauge_code.out.txt
"""
import ast
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, HERE)
import arrows as A                                                  # noqa: E402

FILES = ['backend/tv_operations.py', 'backend/utv_operations.py', 'backend/fv_operations.py',
         'backend/ufv_operations.py', 'backend/t3_orthogonalization.py', 'manifold.py', 'frame_variations_format.py']
LETTERS = {'D', 'U', 'L', 'R', 'V', 'H'}


def check(string, ops):
    ins, out = string.replace('...', '').split('->')
    ins = ins.split(',')
    where = {}
    for sub, op in zip(ins, ops):
        legs = A.CORES[op]
        if len(sub) != len(legs):
            return 'arity', None
        for c, leg in zip(sub, legs):
            where.setdefault(c, []).append((op, leg))
    strict, basis = [], []
    for c, ends in where.items():
        if c in out or len(ends) != 2:
            continue
        (o1, l1), (o2, l2) = ends
        if l1[:3] != l2[:3]:
            basis.append('%s: %s(%s) vs %s(%s)' % (c, o1, A.show(l1), o2, A.show(l2)))
        elif l1[3] == l2[3]:
            strict.append('%s: %s and %s both %s on %s' % (c, o1, o2, l1[3], A.show(l1)[:-1]))
    return strict, basis


def main():
    buf = io.StringIO()
    w = lambda *a: print(*a, file=buf)
    total = typed = n_strict = n_basis = 0
    rows = []
    for rel in FILES:
        tree = ast.parse(open(os.path.join(REPO, 't3toolbox', rel), encoding='utf-8').read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'einsum' and node.args \
                    and isinstance(node.args[0], ast.Constant):
                total += 1
                ops = [a.id if isinstance(a, ast.Name) else None for a in node.args[1:]]
                if not ops or any(o not in LETTERS for o in ops):
                    continue
                strict, basis = check(node.args[0].value, ops)
                if strict == 'arity':
                    rows.append((rel, node.lineno, node.args[0].value, ops, 'arity mismatch (an index letter '
                                 'stands for a leg the table does not have: a matricized or stacked operand)'))
                    continue
                typed += 1
                n_strict += bool(strict)
                n_basis += bool(basis)
                rows.append((rel, node.lineno, node.args[0].value, ops,
                             'basis: %s' % basis if basis else ('strict: %s' % strict if strict else 'ok')))
    w('# probe_gauge_code.py: the arrow rule on the frame/tangent algebra (einsum calls)\n')
    w('einsum calls with a literal string in %d modules: %d; all operands bare frame letters: %d' % (len(FILES), total,
                                                                                                    typed))
    w('flagged by the strict rule (two ends of one sign): %d; by the basis-only rule (different edge or basis): %d'
      % (n_strict, n_basis))
    for r in rows:
        w('  %s:%d  %r %s  -> %s' % r)
    text = buf.getvalue()
    open(os.path.join(HERE, 'probe_gauge_code.out.txt'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
