"""Scout 02: the carrier choice of a jet product is a cost choice too. Shapes only; no arrays, no timings.

jet_contract's rule: the jet operand with the most slots keeps P (the carrier), the first in the string among equals.
For 'PWCa,Caib,PWKCb->PWKCi' with two full jets the carrier is operand 0 (mu, no K) and the K-carrying nu is taken one
coefficient at a time. Compare with the other assignment, for one step with a full carrier, each under its best and
its worst first pair (opt_einsum flop convention; multiplies = half of it where an index is summed).
"""
import opt_einsum

def cost(expanded, shapes, first):
    _, info = opt_einsum.contract_path(expanded, *shapes, shapes=True, optimize=[first, (0, 1)])
    return float(info.opt_cost), float(info.largest_intermediate), info.contraction_list[0][2]

for label, W, K, P, r, n in (('K=8 > P=5', 100000, 8, 5, 50, 20), ('K=2 < P=5', 100000, 2, 5, 50, 20),
                              ('K=1,  P=5', 100000, 1, 5, 50, 20), ('K=8, P=2 (order 1)', 100000, 8, 2, 50, 20)):
    print(f'--- {label}: W={W} K={K} P={P} r={r} n={n}')
    cases = {
        'carrier = mu (today: first among equals)': ('pwa,aib,wkb->pwki', [(P, W, r), (r, n, r), (W, K, r)]),
        'carrier = nu (the K-carrying operand)':    ('wa,aib,pwkb->pwki', [(W, r), (r, n, r), (P, W, K, r)]),
    }
    for name, (expr, shapes) in cases.items():
        rows = [(first,) + cost(expr, shapes, first) for first in ((0, 1), (0, 2), (1, 2))]
        best = min(rows, key=lambda t: t[1])
        _, info = opt_einsum.contract_path(expr, *shapes, shapes=True, optimize='optimal')
        print(f'  {name:42} step {expr!r}')
        for first, flops, inter, s in rows:
            tag = '  <- opt_einsum optimal' if flops == float(info.opt_cost) else ''
            print(f'      first {first} {s:18} flops {flops:.3e}  largest intermediate {inter:.3e}{tag}')
