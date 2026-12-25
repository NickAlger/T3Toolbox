"""Scout 02: which pair goes first, per backend, for representative step strings. Shapes only; no arrays, no timings.

For each case: the literal, the jet sizes, what jet_contract derives (kind, carrier, step string), the numpy path
today (_pairwise_path on the grouped step string), the opt_einsum path jnp.einsum would use ('auto' = jax 0.10 default,
'optimal' = jax 0.4.30 default, 'greedy' for comparison), and for each of the three first pairs the opt_einsum flop
count, a plain multiply count, and the largest intermediate.
"""
import itertools, math
import opt_einsum
import t3toolbox.backend.base.contractions as ct

def shape_of(term, dims, jet):
    shape = ()
    for ch in term.replace('~', ''):
        if ch == 'P':
            shape += jet
        elif ch.isupper():
            shape += dims[ch]
        else:
            shape += (dims[ch],)
    return shape

def analyse(label, literal, jet_sizes, order, dims, carrier_slots=None):
    """jet_sizes: {operand position: jet sizes}; order: the output's jet shape."""
    literal = literal.replace(' ', '')
    terms = literal.split('->')[0].split(',')
    m = len(order)
    lens = dict(P=m, W=len(dims['W']), K=len(dims['K']), C=len(dims['C']))
    print('=' * 110)
    print(f'{label}\n  literal {literal!r}   order={order}   jet sizes={jet_sizes}')
    if m == 0:
        kind, step, carried = 'no jets (one contract call on the literal)', literal, ()
        step_jet = {p: () for p in range(len(terms))}
    else:
        sizes = tuple(jet_sizes.get(p) for p in range(len(terms)))
        roles = ct._jet_roles(literal, sizes, order)
        kind, step = roles.kind, roles.step_subscripts
        box = tuple(n + 1 for n in order)
        step_terms = step.split('->')[0].split(',')
        carried = tuple(p for p, t in enumerate(step_terms) if 'P' in t)
        step_jet = {p: (box if carrier_slots is None else carrier_slots) for p in carried}
        print(f'  kind={kind}  carrier={roles.carrier}  flipped={roles.flipped}  taken={roles.taken}  '
              f'scannable(under scan)={roles.scannable}')
    step_terms = step.split('->')[0].split(',')
    shapes = [shape_of(t, dims, step_jet.get(p, ())) for p, t in enumerate(step_terms)]
    groups = tuple(sorted((g, lens[g]) for g in set(step.replace('~', '')) if g in 'PWKC'))
    expanded, _ = ct._expanded_subscripts(step, tuple(len(s) for s in shapes), groups)
    print(f'  step string handed to contract: {step!r}\n  expanded: {expanded!r}\n  operand shapes: {shapes}')
    if len(step_terms) != 3:
        print('  (2 operands: no order to choose)')
        return
    numpy_path = ct._pairwise_path(step)
    overlaps = {(a, b): sorted((set(step_terms[a]) & set(step_terms[b])) - {'~'})
                for a, b in itertools.combinations(range(3), 2)}
    print(f'  numpy today (_pairwise_path, grouped string): {numpy_path[1:]}   shared symbols per pair: {overlaps}')
    for strategy in ('auto', 'optimal', 'greedy'):
        path, info = opt_einsum.contract_path(expanded, *shapes, shapes=True, optimize=strategy)
        print(f'  opt_einsum {strategy!r:10}: first pair {path[0]}   flops {float(info.opt_cost):.3e}   '
              f'largest intermediate {float(info.largest_intermediate):.3e}')
    names = {p: ('carried jet' if p in carried else 'operand') + f' {p} ({step_terms[p]})' for p in range(3)}
    print('  the three orders:')
    for first in ((0, 1), (0, 2), (1, 2)):
        path, info = opt_einsum.contract_path(expanded, *shapes, shapes=True, optimize=[first, (0, 1)])
        cl = info.contraction_list
        inter = [c[2].split('->')[1] for c in cl][0]
        # a plain count: multiplies = product of the sizes of all indices of each pair step
        mult = sum(math.prod(info.size_dict[ch] for ch in set(c[2].replace(',', '').replace('->', ''))) for c in cl)
        print(f'    first {first}: {step_terms[first[0]]} with {step_terms[first[1]]:8} -> intermediate {inter!r:10} '
              f'size {float(info.largest_intermediate):.3e}   opt_einsum flops {float(info.opt_cost):.3e}   '
              f'multiplies {float(mult):.3e}   steps: {[c[2] for c in cl]}')

for regime, dims in (
        ('REGIME A: bonds larger than the mode rank (r=50, n=20), W=1e5, K=(), C=()',
         dict(W=(100000,), K=(), C=(), a=50, i=20, b=50, o=1000)),
        ('REGIME B: mode rank larger than the bonds (r=10, n=40), W=1e5, K=(), C=()',
         dict(W=(100000,), K=(), C=(), a=10, i=40, b=10, o=1000)),
        ('REGIME C: as A, with a direction stack K=(8,) and a base-point stack C=(3,)',
         dict(W=(100000,), K=(8,), C=(3,), a=50, i=20, b=50, o=1000))):
    print('\n' + '#' * 110 + '\n' + regime + '\n' + '#' * 110)
    p = 4
    analyse('mu step, no jets', 'PWCa,Caib,P~WCi->PWCb', {}, (), dims)
    analyse('mu step, order 4, leaf of a line (2 slots): the step where the carried jet has all 5 slots',
            'PWCa,Caib,P~WCi->PWCb', {0: (p + 1,), 2: (2,)}, (p,), dims)
    analyse('mu step, order 4, same, LAST loop step of a full partner would see a 1-slot carrier (shown for the sizes)',
            'PWCa,Caib,P~WCi->PWCb', {0: (p + 1,), 2: (2,)}, (p,), dims, carrier_slots=(1,))
    analyse('nu step, order 4, leaf of a line', 'Caib,P~WCi,PWKCb->PWKCa', {1: (2,), 2: (p + 1,)}, (p,), dims)
    analyse('nu step, order 4, full leaf (xi_tilde)', 'Caib,PWCi,PWKCb->PWKCa', {1: (p + 1,), 2: (p + 1,)}, (p,), dims)
    analyse('eta step, order 4, two full jets', 'PWCa,Caib,PWKCb->PWKCi', {0: (p + 1,), 2: (p + 1,)}, (p,), dims)
    analyse('H readout, order 4, leaf of a line', 'PWCa,P~WCi,PWKCb->KCaib',
            {0: (p + 1,), 1: (2,), 2: (p + 1,)}, (p,), dims)
    analyse('eta_top readout, corner 4', 'PWCa,Caib,PWKCb->WKCi', {0: (p + 1,), 2: (p + 1,)}, (p,), dims)
