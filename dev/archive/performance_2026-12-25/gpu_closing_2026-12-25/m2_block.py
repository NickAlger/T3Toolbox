"""M2: the peak device memory and the warm time of one engine call, compiled or operation by operation.  One case, one process.

  python m2_peak.py --case jets_fg --size medium --layout ragged --W 300000 --compiled 1 --out results/m2.jsonl

The frame, the sample, y and the held variables are made in numpy on the host, so that the device's peak is the call's alone:
in_use = the bytes of the inputs on the device before the call; peak = peak_bytes_in_use after the first call.
"""
import argparse, os
import numpy as np
import jax, jax.numpy as jnp
import problems as pb
import t3toolbox.manifold as t3m
import t3toolbox.fitting as fitting
import t3toolbox.backend.sampling.sampling_variables as sv

CASES = {'probe_munu': ('probe', ('mu', 'nu')), 'probe_z': ('probe', ('z',)), 'apply_fg': ('apply', ('f', 'g')), 'jets_fg': ('jets', ('f', 'g')),
         'apply_gn': ('apply', ('JtJp',)), 'jets_gn': ('jets', ('JtJp',))}                       # gn: with the default hold list held
ap = argparse.ArgumentParser()
ap.add_argument('--case', choices=tuple(CASES)); ap.add_argument('--size', default='medium'); ap.add_argument('--layout', default='ragged')
ap.add_argument('--W', type=int, default=300000); ap.add_argument('--compiled', type=int, default=1); ap.add_argument('--out', default='results/m2.jsonl')
ap.add_argument('--block', type=int, default=0, help='eager only: wait for every contraction, so that python does not run ahead of the device')
a = ap.parse_args()
if a.block:
    import t3toolbox.backend.base.contractions as contractions
    def waiting(fn): return lambda *args, **kw: jax.block_until_ready(fn(*args, **kw))
    contractions.jet_contract, contractions.contract = waiting(contractions.jet_contract), waiting(contractions.contract)
kind, want = CASES[a.case]; d, N, r = pb.SIZES[a.size]; rng = np.random.default_rng(5)
order = (1,) if kind == 'jets' else ()
ww = pb.unit_vectors(a.W, d, N, 1000)
if kind == 'jets':
    ww = [np.stack(two) for two in zip(ww, pb.unit_vectors(a.W, d, N, 2000))]
y = 1e-3 * rng.standard_normal(a.W) if kind == 'apply' else [1e-3 * rng.standard_normal(w.shape) for w in ww]
batch = fitting.ApplyBatch((), ww, y) if kind == 'apply' else fitting.ProbeBatch(order, ww, y)
batch = batch.pack() if a.layout == 'uniform' else batch
x = pb.as_layout(pb.make_target(a.size, seed=1), a.layout)
few = batch.take(np.arange(2))
raw = lambda v: v.array if hasattr(v, 'array') else v                                                   # the engine takes a packed batch's bare arrays
model = fitting.local_model(t3m.MANIFOLD, few, x).backend                                              # numpy: only its frame and centers
frame, centers, engine_kind = model.frame, model.centers, 'apply' if kind == 'apply' else 'probe'
given = dict(order=order, centers=centers)
if want != ('mu', 'nu') and want != ('z',):
    given['y'] = raw(batch.y)
if a.case.endswith('gn'):
    names = fitting.Plan().hold
    values = sv.sampling_variables(engine_kind, frame, raw(batch.sample), names, order=order, centers=centers, y=raw(batch.y))
    given['held'] = sv.HeldVariables().with_values(**dict(zip(names, values)))
    given['coordinates'] = model.riesz(model.gradient)
put = lambda t: jax.tree_util.tree_map(jax.device_put, t)
frame = (put(frame[:-2]) + tuple(frame[-2:])) if a.layout == 'uniform' else put(tuple(frame))        # shapes and masks stay on the host
sample, given = put(raw(batch.sample)), {k: v if k == 'order' else put(v) for k, v in given.items()}
pb.ready((frame, sample, given))
dtypes = {str(l.dtype) for l in jax.tree_util.tree_leaves((frame[:4], sample, given)) if hasattr(l, 'dtype')}
before = pb.memory()
call = lambda sample, given, compiled: sv.sampling_variables(engine_kind, frame, sample, want, compiled=compiled, **given)
line = dict(case=a.case, size=a.size, layout=a.layout, W=a.W, compiled=a.compiled, block=a.block, in_use=before['bytes_in_use'], peak_before=before['peak_bytes_in_use'],
            dtypes=sorted(dtypes))
try:
    out = pb.ready(call(sample, given, bool(a.compiled)))
    line['peak'] = pb.memory()['peak_bytes_in_use']
    line['out'] = sum(l.nbytes for l in jax.tree_util.tree_leaves(out))
    line['check'] = float(sum(jnp.sum(l * l) for l in jax.tree_util.tree_leaves(out)))
    del out
    line['time'] = pb.timed(lambda: call(sample, given, bool(a.compiled)))
    line['peak_end'] = pb.memory()['peak_bytes_in_use']
except Exception as e:
    line['error'] = str(e)[:300]
if a.compiled:
    try:                                                                                              # XLA's figures; compiled again, not run
        rest = {k: v for k, v in given.items() if k != 'order'}
        m = jax.jit(lambda s, g: call(s, dict(g, order=order), True)).lower(sample, rest).compile().memory_analysis()
        line['xla'] = dict(temp=m.temp_size_in_bytes, output=m.output_size_in_bytes, argument=m.argument_size_in_bytes)
    except Exception as e:
        line['xla_error'] = str(e)[:300]
pb.write(a.out, **line)
print({k: v for k, v in line.items() if k != 'time'}, line.get('time', {}).get('median'), flush=True)
