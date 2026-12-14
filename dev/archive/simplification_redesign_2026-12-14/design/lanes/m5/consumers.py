# For each manifold graph: for each row, the stores it reads (with driver), and the bonds of each bond variable it reads.
import t3toolbox.backend.sampling.sampling_variables as sv
STORES = {'D','U','L','R'}
ARGS = sv._ARGUMENTS
def is_bond(name):
    t = sv._table_name(name)
    return t in sv._SHAPES and sv._SHAPES[t][0]=='bond'
for kind in ('probe','apply','entries'):
    g = sv._GRAPHS[kind,'_manifold']
    print('=====', kind)
    consumers = {}
    for r in g:
        drv, step = r.step
        stores = [x for x in r.reads if x in STORES]
        bondreads = []
        for k, x in enumerate(r.reads):
            if is_bond(x):
                if drv in ('site','left','right'):
                    off = sv._BOND_OFFSET[sv._letter(x)]
                    rng = '0..d-1' if off==0 else '1..d'
                elif step=='close_step':
                    rng='d'
                else:
                    rng='all'
                bondreads.append((x,rng))
                consumers.setdefault(x,set()).add((r.name, rng))
        if r.start and r.start not in sv._STARTS:
            consumers.setdefault(r.start,set()).add((r.name,'start'))
        print(f'{r.name:22s} {drv:5s} {step:24s} stores={stores} bondreads={bondreads} needs={sorted(r.needs)} start={r.start}')
    print('-- consumers of bond variables:')
    for x, s in sorted(consumers.items()):
        if is_bond(x): print('  ', x, sorted(s))
