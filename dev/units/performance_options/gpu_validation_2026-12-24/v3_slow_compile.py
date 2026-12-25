"""V3: a first pair that XLA compiles for minutes.  Compile seconds of the exact apply product under each pair of one step.

  python v3_slow_compile.py 'PWKCa,P~WCi,PWCb->KCaib' 65536
"""
import dataclasses as dc, sys, time
import jax
import problems as pb
import t3toolbox.manifold as t3m, t3toolbox.fitting as fitting
step, W = sys.argv[1], int(sys.argv[2])
batch = pb.on_device(pb.make_batch('large', 'apply', W))
x = pb.make_target('large', 1).to_jax()
model = fitting.local_model(t3m.MANIFOLD, batch, x, hessian='exact').backend
g = model.gradient
for table in ({}, {step: (0, 1)}, {step: (0, 2)}, {step: (1, 2)}):
    m = dc.replace(model, plan=fitting.Plan(first_pairs=table))
    low = jax.jit(lambda m, p: m.hvp(p)).lower(m, g)
    t = time.perf_counter(); low.compile(); print(W, table, 'compiled in %.1f s' % (time.perf_counter() - t), flush=True)
