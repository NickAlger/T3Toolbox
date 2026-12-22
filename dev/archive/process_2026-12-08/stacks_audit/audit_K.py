"""Audit of the engine's declared graph against the propagation rule for the stack K:
a derived variable carries K exactly when something it reads carries K. The K-carrying leaves are the direction's
arrays (V, H, D_dot, L_dot) and, on the route of a held Jp, the held Jp."""
import t3toolbox.backend.sampling.sampling_variables as sv

K_LEAVES = {'V', 'H', 'D_dot', 'L_dot'}
for key, graph in sorted(sv._GRAPHS.items()):
    rules = list(graph) if not isinstance(graph, dict) else [r for rs in graph.values() for r in (rs if isinstance(rs, (list, tuple)) and rs and isinstance(rs[0], sv.Rule) else [rs])]
    made = {}
    for r in rules:
        made.setdefault(r.name, []).append(r)
    # propagated K per rule, to a fixed point (a name with several route rows: K if any route has it)
    prop = {}
    changed = True
    while changed:
        changed = False
        for r in rules:
            k = any(x in K_LEAVES or any(prop.get((x, i), False) for i in range(len(made.get(x, []))))
                    for x in tuple(r.reads) + ((r.start,) if r.start and r.start not in sv._STARTS else ())) or (sv._HELD_JP in r.needs)
            idx = (r.name, made[r.name].index(r))
            if prop.get(idx, False) != k:
                prop[idx] = k; changed = True
    bad = []
    for r in rules:
        idx = (r.name, made[r.name].index(r))
        if prop.get(idx, False) != r.carries_K:
            bad.append((r.name, 'declared K=%s' % r.carries_K, 'propagated K=%s' % prop.get(idx, False), 'reads', r.reads, 'needs', sorted(r.needs)))
    print('%-24s %3d rows, %2d with K declared; out of line: %d' % (key, len(rules), sum(r.carries_K for r in rules), len(bad)))
    for b in bad:
        print('    ', b)
