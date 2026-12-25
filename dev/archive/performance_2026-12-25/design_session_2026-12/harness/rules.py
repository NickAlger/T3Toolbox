"""Candidate rules for the two step-level choices of the prototype hooks (perf_design; not library code).

A three-operand contraction is always run as two pairwise contractions. A rule for the first pair is a function

    rule(grouped, expanded, shapes) -> (i, j)

where ``grouped`` is the step string with group letters (``'PWCa,Caib,~WCi->PWCb'``), ``expanded`` the einsum string
it expands to, and ``shapes`` the operand shapes. ``pair_costs`` gives, for each of the three pairs, what a rule can
know without running anything.
"""
import math
from typing import Callable, Dict, Tuple

PAIRS = ((0, 1), (0, 2), (1, 2))


def _sizes(expanded: str, shapes) -> Tuple[Tuple[str, ...], str, Dict[str, int]]:
    ins, out = expanded.replace(' ', '').split('->')
    terms = tuple(ins.split(','))
    size = {}
    for term, shape in zip(terms, shapes):
        assert len(term) == len(shape), (expanded, shapes)
        for letter, n in zip(term, shape):
            size[letter] = max(size.get(letter, 1), n)      # a size of 1 against another size: the ~ broadcast
    return terms, out, size


def pair_costs(expanded: str, shapes) -> Dict[Tuple[int, int], Dict[str, float]]:
    """For each first pair: multiplications of the first and of the second contraction, the size of the intermediate,
    and whether each contraction sums an index (False: an outer product, batched over what the two share)."""
    terms, out, size = _sizes(expanded, shapes)
    prod = lambda letters: math.prod(size[c] for c in letters)
    costs = {}
    for i, j in PAIRS:
        k = 3 - i - j
        both = set(terms[i]) | set(terms[j])
        inter = both & (set(terms[k]) | set(out))
        costs[i, j] = dict(first=prod(both), second=prod(inter | set(terms[k])), intermediate=prod(inter),
                           first_sums=bool(both - inter), second_sums=bool((inter | set(terms[k])) - set(out)))
    return costs


def _positional(pair):
    return lambda grouped, expanded, shapes: pair


def _fewest_flops(grouped, expanded, shapes):
    costs = pair_costs(expanded, shapes)
    return min(PAIRS, key=lambda p: costs[p]['first'] + costs[p]['second'])


def _smallest_intermediate(grouped, expanded, shapes):
    costs = pair_costs(expanded, shapes)
    return min(PAIRS, key=lambda p: (costs[p]['intermediate'], costs[p]['first'] + costs[p]['second']))


def _flops_then_small(grouped, expanded, shapes, tolerance=0.10):
    costs = pair_costs(expanded, shapes)
    flops = {p: costs[p]['first'] + costs[p]['second'] for p in PAIRS}
    best = min(flops.values())
    near = [p for p in PAIRS if flops[p] <= (1 + tolerance) * best]
    return min(near, key=lambda p: costs[p]['intermediate'])


def _core(grouped):
    """The position of the operand with no sample group W (a core), or None (a readout of three sample operands)."""
    terms = grouped.split('->')[0].split(',')
    cores = [p for p, term in enumerate(terms) if 'W' not in term]
    return cores[0] if len(cores) == 1 else None


def _core_last(grouped, expanded, shapes):
    """The two operands that carry samples first (a product batched over the samples), then one contraction with the core."""
    c = _core(grouped)
    if c is None:
        return _smallest_intermediate(grouped, expanded, shapes)
    return tuple(p for p in range(3) if p != c)


def _core_with(largest: bool):
    def rule(grouped, expanded, shapes):
        c = _core(grouped)
        if c is None:
            return _smallest_intermediate(grouped, expanded, shapes)
        others = [p for p in range(3) if p != c]
        pick = (max if largest else min)(others, key=lambda p: math.prod(shapes[p]))
        return tuple(sorted((c, pick)))
    return rule


FIRST_PAIR_RULES: Dict[str, Callable] = {
    'pair01': _positional((0, 1)), 'pair02': _positional((0, 2)), 'pair12': _positional((1, 2)),
    'flops': _fewest_flops, 'small': _smallest_intermediate, 'flops_then_small': _flops_then_small,
    'core_last': _core_last, 'core_with_largest': _core_with(True), 'core_with_smallest': _core_with(False),
}

# The carried jet of a product, among the jet operands tied in slots: rule(subscripts, terms, tied) -> one of tied.
CARRIER_RULES: Dict[str, Callable] = {
    'first': lambda subscripts, terms, tied: tied[0],                                   # today's
    'last': lambda subscripts, terms, tied: tied[-1],
    'most_axes': lambda subscripts, terms, tied: max(tied, key=lambda p: (len(terms[p]), -p)),    # e.g. the one with K
    'fewest_axes': lambda subscripts, terms, tied: min(tied, key=lambda p: (len(terms[p]), p)),
}


def set_hooks(first_pair=None, carrier=None, form=None, sites=None):
    """Set the prototype hooks of the scratch library copy. Call once, before anything is traced."""
    import t3toolbox.backend.base.contractions as contractions
    import t3toolbox.backend.base.common as common
    import t3toolbox.backend.sampling.sampling_variables as sampling_variables
    contractions.PROTO_FIRST_PAIR = None if first_pair in (None, 'default') else FIRST_PAIR_RULES[first_pair]
    contractions.PROTO_CARRIER = None if carrier in (None, 'default') else CARRIER_RULES[carrier]
    sampling_variables.PROTO_FORM = None if form in (None, 'default') else form
    common.PROTO_SITE_MAP[0] = 'scan' if sites in (None, 'default', 'scan') else sites
