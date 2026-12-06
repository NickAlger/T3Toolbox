"""K6, part R's reviewer (Claude), 2026-12-04: the fold of part A's value tests (decision 164), assertion by
assertion, and what else part R removes from a test file.

    python3 c_fold.py T_TREE R_TREE

For each test file part R changes, every assertion statement of T (a call whose name starts with `assert`, or
`np.testing.assert_*`, or a `with self.assertRaises*` header) is normalized (`ast.unparse`, the test's local names
kept) and looked for in R's same file, anywhere (a multiset: each R assertion matches one T assertion). Printed: per
file, per T class and method, the assertions of T with no verbatim match in R, for reading by hand (a renamed
local, a loop rewritten, or an assertion lost). Subtest-label and docstring changes are not assertions.
"""
import ast
import collections
import sys

FILES = ('tests/test_jets.py', 'tests/test_data_preparation.py', 'tests/test_dispatch.py', 'tests/test_jax_absent.py',
         'tests/backend/test_padded_start.py', 'tests/_derivative_data.py', 'tests/test_block_sums.py',
         'tests/test_frontend_sampling.py', 'tests/test_sampling_typed.py', 'tests/test_type_laws.py')


def is_assert(node):
    f = node.func if isinstance(node, ast.Call) else None
    name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else '')
    return name.startswith('assert')


def assertions(tree):
    """(class, method, text) for every assertion call (outermost) in a test method."""
    out = []
    for c in tree.body:
        if not isinstance(c, ast.ClassDef):
            continue
        for m in c.body:
            if not isinstance(m, ast.FunctionDef):
                continue
            seen = set()
            for node in ast.walk(m):
                if isinstance(node, ast.Call) and is_assert(node) and id(node) not in seen:
                    for sub in ast.walk(node):
                        seen.add(id(sub))
                    out.append((c.name, m.name, ' '.join(ast.unparse(node).split())))
    return out


def main(t_root, r_root):
    for path in FILES:
        t = assertions(ast.parse(open('%s/%s' % (t_root, path)).read()))
        r = assertions(ast.parse(open('%s/%s' % (r_root, path)).read()))
        pool = collections.Counter(text for _, _, text in r)
        missing = []
        for cls, meth, text in t:
            if pool[text] > 0:
                pool[text] -= 1
            else:
                missing.append((cls, meth, text))
        new = sum(pool.values())
        print('== %s: T %d assertions, R %d; T without a verbatim match in R: %d; R new: %d'
              % (path, len(t), len(r), len(missing), new))
        last = None
        for cls, meth, text in missing:
            if (cls, meth) != last:
                print('  %s.%s' % (cls, meth))
                last = (cls, meth)
            print('      ' + text[:230])


if __name__ == '__main__':
    main(*sys.argv[1:3])
