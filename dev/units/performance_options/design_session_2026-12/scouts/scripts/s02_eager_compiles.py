"""Scout 02: backend compiles of an eager jax `contract` call when only W changes (arrays built before counting)."""
import collections
import numpy as np, jax, jax.numpy as jnp, jax.monitoring
from t3toolbox.backend.base.contractions import contract
events = collections.Counter()
jax.monitoring.register_event_duration_secs_listener(lambda name, secs, **kw: events.update([name.split('/')[-1]]))
G = jnp.ones((3, 4, 5))
ops = {W: (jnp.ones((W, 3)), jnp.ones((W, 4))) for W in (7, 9, 11)}
for W in (7, 7, 9, 11, 9):
    for o in ops[W]: o.block_until_ready()
    events.clear()
    contract('WCa,Caib,WCi->WCb', ops[W][0], G, ops[W][1]).block_until_ready()
    print(f'  W={W:2}: {dict(events)}')
