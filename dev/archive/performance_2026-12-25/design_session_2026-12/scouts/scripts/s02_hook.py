"""Scout 02: (1) does jnp.einsum honour an explicit pairwise path? (2) the vocabulary of 3-operand step strings that
jet_contract hands `contract` for the engine's literals with the library's jet shapes. No timings."""
import ast, collections, pathlib, sys
import numpy as np
import jax, jax.numpy as jnp
import t3toolbox.backend.base.contractions as ct

# (1) explicit path on jax: the shapes of the first dot_general's operands tell which pair went first
m, G, x = jnp.ones((64, 3)), jnp.ones((3, 4, 5)), jnp.ones((64, 4))
for path in ('auto', [(0, 1), (0, 1)], [(0, 2), (0, 1)], [(1, 2), (0, 1)]):
    jaxpr = jax.make_jaxpr(lambda a, b, c: jnp.einsum('ca,aib,ci->cb', a, b, c, optimize=path))(m, G, x).jaxpr
    firsts = [tuple(v.aval.shape for v in e.invars) for e in jaxpr.eqns if e.primitive.name == 'dot_general']
    print(f'  jnp.einsum optimize={str(path):22} dot_general operand shapes, in order: {firsts}')

# (2) the step strings
sys.path.insert(0, '<the repository>/tests')
import _jet_contract_cases as cases
src = pathlib.Path('<the repository>/t3toolbox/backend/sampling/sampling_steps.py').read_text()
literals = set()
for node in ast.walk(ast.parse(src)):
    if isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'jet_contract':
        literals.add(node.args[0].value)
steps = collections.defaultdict(set)     # step string -> the literals it came from
for lit in sorted(literals):
    terms = lit.split('->')[0].split(',')
    jets = [p for p, t in enumerate(terms) if 'P' in t]
    if len(terms) != 3:
        continue
    for order in ((1,), (4,)):
        box = (order[0] + 1,)
        # every jet operand either full or a 2-slot line where its W is marked '~' (a leaf of an input line)
        options = [[box] + ([(min(2, box[0]),)] if '~W' in terms[p] else []) for p in jets]
        import itertools
        for combo in itertools.product(*options):
            sizes = tuple(dict(zip(jets, combo)).get(p) for p in range(3))
            roles = ct._jet_roles(lit, sizes, order)
            steps[(roles.kind, roles.step_subscripts)].add(lit)
print(f'\n  3-operand literals in sampling_steps.py (with ~): {sum(1 for l in literals if l.count(",") == 2)}')
print(f'  distinct 3-operand step strings handed to contract (orders 1 and 4, full or line leaves): {len(steps)}')
by_path = collections.Counter()
for (kind, step), lits in sorted(steps.items()):
    path = ct._pairwise_path(step)[1]
    t = step.split('->')[0].split(',')
    carried = [p for p, s in enumerate(t) if 'P' in s]
    tag = ''
    if kind == 'product':
        core = [p for p, s in enumerate(t) if s.replace('~', '')[0] in 'CK' and 'W' not in s]
        tag = 'carried jet with core FIRST' if set(path) == set(carried + core) else 'coefficient with core first'
    else:
        tag = 'folds the two jets first' if set(path) == set(carried) else 'other'
    by_path[(kind, tag)] += 1
    print(f'    {kind:8} {step:30} numpy first pair {path}  {tag}')
print('  summary:', dict(by_path))
