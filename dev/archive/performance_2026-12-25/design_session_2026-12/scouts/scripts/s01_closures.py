"""Scout script (read-only): the ordered rule lists the engine resolves for typical calls."""
import t3toolbox.backend.sampling.sampling_variables as sv

def show(title, kind, want, held=(), present=()):
    rules = sv._closure(kind, tuple(want), frozenset(held), frozenset(present))
    print('\n== %s: kind=%s want=%s held=%s present=%s  -> %d rules' % (title, kind, want, sorted(held), sorted(present), len(rules)))
    for r in rules:
        print('   %-22s %-6s %-24s reads=%s%s%s' % (r.name, r.step[0], r.step[1], ','.join(r.reads),
              ' K' if r.carries_K else '', (' start=' + '*'.join(r.start)) if r.start else ''))

M, CW = '_manifold', '_corewise'
show('probe forward (t3_probe, corewise point)', 'probe', ('z',), present={CW})
show('apply forward (t3_apply)', 'apply', ('z',), present={CW})
show('entries forward', 'entries', ('z',), present={CW})
show('tv_probe (Jp, manifold)', 'probe', ('Jp',), present={M, 'coordinates'})
show('tv_probe_transpose (JtJp from held seed)', 'probe', ('JtJp',), held={'JtJp_seed'}, present={M, 'held:JtJp_seed'})
show('tv_apply_transpose', 'apply', ('JtJp',), held={'JtJp_seed'}, present={M, 'held:JtJp_seed'})
show('fit f,g (manifold, nothing held) + hold list', 'probe', ('f', 'g', 'xi', 'mu', 'nu', 'eta', 'r'), present={M, 'y', 'centers'})
show('GN product JtJp (held xi,mu,nu,eta,r)', 'probe', ('JtJp',), held={'xi', 'mu', 'nu', 'eta', 'r'}, present={M, 'y', 'centers', 'coordinates'})
show('GN product JtJp nothing held', 'probe', ('JtJp',), present={M, 'y', 'centers', 'coordinates'})
show('gn_quadratic Jp_norm_sq (held)', 'probe', ('Jp_norm_sq',), held={'xi', 'mu', 'nu', 'eta', 'r'}, present={M, 'y', 'centers', 'coordinates'})
show('exact Hessian: JtJp+Kp (held xi,mu,nu,eta,r)', 'probe', ('JtJp', 'Kp'), held={'xi', 'mu', 'nu', 'eta', 'r'},
     present={M, 'y', 'centers', 'coordinates', 'core_directions'})
show('exact Hessian apply: JtJp+Kp (held)', 'apply', ('JtJp', 'Kp'), held={'xi', 'mu', 'nu', 'eta', 'r'},
     present={M, 'y', 'centers', 'coordinates', 'core_directions'})
show('corewise hessian wrapper (Kp, held w_tilde)', 'probe', ('Kp',), held={'w_tilde'}, present={CW, 'core_directions'})
show('corewise fit f,g', 'probe', ('f', 'g'), present={CW, 'y'})

print('\ngraph sizes:', {k: len(v) for k, v in sv._GRAPHS.items()})
print('closure cache:', sv._closure.cache_info())
print('HeldVariables slots:', len(sv.HeldVariables.slots()))
