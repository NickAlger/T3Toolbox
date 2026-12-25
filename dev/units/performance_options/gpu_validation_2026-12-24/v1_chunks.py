"""V1: the time of a Hessian product against the chunk size, on one fixed problem; the ladder is run up, then down (does order matter?).

  python v1_chunks.py --size large --kind apply --hessian gauss_newton --layout ragged --W 524288
"""
import argparse, gc, os
import jax
import problems as pb
import t3toolbox.manifold as t3m, t3toolbox.fitting as fitting
ap = argparse.ArgumentParser()
for k, v in dict(size='large', kind='apply', hessian='gauss_newton', layout='ragged').items(): ap.add_argument('--' + k, default=v)
ap.add_argument('--W', type=int, default=2 ** 19); ap.add_argument('--least', type=int, default=2048); a = ap.parse_args()
batch = pb.make_batch(a.size, a.kind, a.W); batch = batch.pack() if a.layout == 'uniform' else batch
x = pb.as_layout(pb.make_target(a.size, 1), a.layout).to_jax()
hvp = jax.jit(lambda m, p: m.hvp(p))
sizes = [2 ** k for k in range(30) if a.least <= 2 ** k <= a.W]
seconds, scratch = {}, {}
for B in sizes + sizes[::-1]:
    try:
        model = fitting.local_model(t3m.MANIFOLD, pb.on_device(batch.chunked(B)), x, hessian=a.hessian, plan=fitting.Plan(chunk_ndim=1)).backend
        g = model.gradient
        seconds.setdefault(B, []).append(pb.timed(lambda: hvp(model, g), 7)['median'])
        if B not in scratch: scratch[B] = hvp.lower(model, g).compile().memory_analysis().temp_size_in_bytes
    except Exception as e:
        print(B, str(e)[:120]); seconds.setdefault(B, []).append(None)
    model = g = None; gc.collect()
pb.write('results/v1_chunks.jsonl', **vars(a), xla_flags=os.environ.get('XLA_FLAGS', ''), seconds=seconds, scratch=scratch)
print(vars(a)); [print('B %7d  up %s  down %s  scratch %.2f GB' % (B, *seconds[B], scratch.get(B, 0) / 1e9)) for B in sizes]
