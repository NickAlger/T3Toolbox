"""V4, what still compiles: the names of the programs jax compiles in one level of a fit (jax_log_compiles), by plan.

  python v4_names.py --layout ragged --chunk 0
"""
import argparse, collections, logging, re, sys, traceback
import jax
import problems as pb
import t3toolbox.manifold as t3m, t3toolbox.fitting as fitting, t3toolbox.optimizers as optimizers
ap = argparse.ArgumentParser(); ap.add_argument('--layout', default='ragged'); ap.add_argument('--chunk', type=int, default=0)
ap.add_argument('--compiled', type=int, default=1)
ap.add_argument('--W', type=int, default=20000); a = ap.parse_args()
batch = pb.make_batch('small', 'apply', a.W)
batch = batch.pack() if a.layout == 'uniform' else batch
batch = pb.on_device(batch.chunked(a.chunk) if a.chunk else batch)
plan = fitting.Plan(chunk_ndim=1 if a.chunk else None, compiled=bool(a.compiled))
names, secs = collections.Counter(), collections.Counter()
where, where_s = collections.Counter(), collections.Counter()            # by the step of newton_cg that compiled, and what it called
class H(logging.Handler):
    def emit(self, record):
        m = re.match(r'Finished XLA compilation of (.*) in ([\d.e-]+) sec', record.getMessage())
        if m:
            names[m[1]] += 1; secs[m[1]] += float(m[2])
            stack = [f for f in traceback.extract_stack() if '/t3toolbox/' in f.filename and 'type_patterns' not in f.filename]
            i = max([k for k, f in enumerate(stack) if f.name == 'newton_cg'], default=-1)
            label = ' > '.join(f.name for f in stack[i + 1:i + 4] if f.name[0] != '<') or 'newton_cg itself'
            f = sys._getframe()
            while f and f.f_code.co_name != '_member': f = f.f_back
            label += ' : ' + (str([v for v in f.f_locals.values() if isinstance(v, str)][:1]) if f else m[1])     # which member of the geometry, or the program
            where[label] += 1; where_s[label] += float(m[2])
log = logging.getLogger('jax'); log.addHandler(H()); log.propagate = False
jax.config.update('jax_log_compiles', True)
fit = lambda x0: optimizers.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=6, use_jit=True, plan=plan)[0]
x = fit(pb.as_layout(pb.zero_start('small', 3), a.layout).to_jax())
first = sum(names.values()); names.clear(); secs.clear(); where.clear(); where_s.clear()
x = x.to_t3() if a.layout == 'uniform' else x                            # the second level: what a ladder pays at each level
fit(pb.as_layout(x.to_numpy().resize((40,) * 6, *pb.ranks(4, 6, 40)), a.layout).to_jax())
print('== %s compiled %d chunk %d: first level %d compiles, second level %d, %.1f s' % (a.layout, a.compiled, a.chunk, first, sum(names.values()), sum(secs.values())))
for n, c in sorted(names.items(), key=lambda t: -secs[t[0]])[:25]:
    print('%4d  %6.2f s  %s' % (c, secs[n], n))
print('by caller:')
for n, c in sorted(where.items(), key=lambda t: -where_s[t[0]])[:22]:
    print('%4d  %6.2f s  %s' % (c, where_s[n], n))
