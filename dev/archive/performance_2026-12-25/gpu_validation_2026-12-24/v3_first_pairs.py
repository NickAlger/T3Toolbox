"""V3: which pair a three-operand step contracts first, on the Hessian product of a fit: each step's other two pairs, then greedily.

  python v3_first_pairs.py --size large --kind jets --hessian exact --layout ragged --W 32768
"""
import argparse, json
import jax
import problems as pb
import t3toolbox.manifold as t3m
import t3toolbox.fitting as fitting
import t3toolbox.backend.base.contractions as contractions
from t3toolbox.backend.sampling.sampling_steps import THREE_OPERAND_STEPS

ap = argparse.ArgumentParser()
ap.add_argument('--size', default='large'); ap.add_argument('--kind', default='jets'); ap.add_argument('--hessian', default='exact')
ap.add_argument('--layout', default='ragged'); ap.add_argument('--W', type=int, default=32768); ap.add_argument('--chunk', type=int, default=0)
ap.add_argument('--out', default='results/v3.jsonl'); a = ap.parse_args()

batch = pb.make_batch(a.size, a.kind, a.W)
batch = batch.pack() if a.layout == 'uniform' else batch
batch = pb.on_device(batch.chunked(a.chunk) if a.chunk else batch)
x = pb.make_target(a.size, seed=1)                                         # a point of full rank, not the target
x = pb.as_layout(x, a.layout).to_jax()
base = fitting.Plan(chunk_ndim=1 if a.chunk else None)

seen, plain = [], contractions.jet_contract
def spy(string, *args, **kw):
    if string in THREE_OPERAND_STEPS and string not in seen:
        seen.append(string)
    return plain(string, *args, **kw)

def model_of(plan):
    m = fitting.local_model(t3m.MANIFOLD, batch, x, hessian=a.hessian, plan=plan).backend
    return m, m.gradient
hvp = jax.jit(lambda m, p: m.hvp(p))
model, g = model_of(base)
contractions.jet_contract = spy
jax.make_jaxpr(lambda m, p: m.hvp(p))(model, g)
contractions.jet_contract = plain
print('steps of the product:', seen, flush=True)

import dataclasses as dc
def time_of(table):
    m = dc.replace(model, plan=dc.replace(base, first_pairs=table))        # what the model holds is the same
    return pb.timed(lambda: hvp(m, g), 9)['median']
default = time_of({}); again = time_of({})
rows = {}
for s in seen:
    rows[s] = {str(pair): time_of({s: pair}) / default for pair in ((0, 1), (0, 2), (1, 2))}
    print('%-32s' % s, {k: round(v, 3) for k, v in rows[s].items()}, flush=True)
best, table = default, {}
for s in sorted(seen, key=lambda s: min(rows[s].values())):
    pair = eval(min(rows[s], key=rows[s].get))
    t = time_of({**table, s: pair})
    if t < 0.99 * best:
        best, table = t, {**table, s: pair}
pb.write(a.out, **vars(a), steps=seen, default=default, default_again=again, relative=rows, greedy={k: v for k, v in table.items()},
         greedy_relative=best / default)
print('default %.4f s (again %.4f); greedy %.3f of it with %s' % (default, again, best / default, table), flush=True)
