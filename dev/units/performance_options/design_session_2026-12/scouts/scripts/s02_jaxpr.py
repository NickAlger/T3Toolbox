"""Scout 02: what one contract / jet_contract call becomes under jax tracing. Tiny sizes; counts only, no timings.

(a) primitives per `contract` call (is there a reshape? how many dot_general / transpose?), with multi-axis groups
(b) jet_contract 'loop' vs 'scan' at several orders: primitive counts at top level and inside the scan body
(c) traces and backend compiles, counted with jax.monitoring, for a jitted wrapper and for eager calls
(d) StableHLO as lowered, and the HLO after XLA's optimization passes (CPU), for one 3-operand contraction
"""
import collections, re
import numpy as np
import jax, jax.numpy as jnp
import jax.monitoring
import t3toolbox.backend.base.contractions as ct
from t3toolbox.backend.base.contractions import contract, jet_contract, GroupLengths

print('jax', jax.__version__, ' numpy', np.__version__)

def count(jaxpr, acc=None, depth=0, where='top'):
    """Primitive counts, by where they sit: 'top' or inside a scan/while/cond body."""
    acc = acc if acc is not None else collections.defaultdict(collections.Counter)
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        acc[where][name] += 1
        for v in eqn.params.values():
            subs = v if isinstance(v, (tuple, list)) else (v,)
            for s in subs:
                inner = getattr(s, 'jaxpr', None)
                if inner is not None and hasattr(inner, 'eqns'):
                    count(inner, acc, depth + 1, where=name + '-body' if name in ('scan', 'while', 'cond') else where)
    return acc

def show(label, fn, *args):
    acc = count(jax.make_jaxpr(fn)(*args).jaxpr)
    for where, c in acc.items():
        keys = ('dot_general', 'transpose', 'reshape', 'squeeze', 'broadcast_in_dim', 'pad', 'concatenate', 'add',
                'slice', 'rev', 'scan', 'while', 'mul', 'reduce_sum')
        print(f'  {label:58} [{where:9}] total={sum(c.values()):3d}  ' +
              ' '.join(f'{k}={c[k]}' for k in keys if c[k]))
    return acc

rng = np.random.default_rng(0)
def arr(*shape):
    return jnp.asarray(rng.standard_normal(shape), dtype=jnp.float32)

print('\n(a) one contract call')
show("2 ops 'Cio,WCo->WCi' W=1 C=1", lambda A, x: contract('Cio,WCo->WCi', A, x), arr(2, 4, 3), arr(5, 2, 3))
show("3 ops 'WCa,Caib,WCi->WCb' W=1 C=0", lambda m, G, x: contract('WCa,Caib,WCi->WCb', m, G, x),
     arr(7, 3), arr(3, 4, 5), arr(7, 4))
show("3 ops 'WCa,Caib,WCi->WCb' W=2 axes C=2 axes", lambda m, G, x: contract('WCa,Caib,WCi->WCb', m, G, x),
     arr(7, 6, 2, 2, 3), arr(2, 2, 3, 4, 5), arr(7, 6, 2, 2, 4))
show("3 ops with K: 'WKCa,Caib,WCi->WKCb' 1 axis each", lambda m, G, x: contract('WKCa,Caib,WCi->WKCb', m, G, x),
     arr(7, 2, 2, 3), arr(2, 3, 4, 5), arr(7, 2, 4))
show("3 ops, '~W' on a size-1 leaf: 'WCa,Caib,~WCi->WCb'", lambda m, G, x: contract('WCa,Caib,~WCi->WCb', m, G, x),
     arr(7, 3), arr(3, 4, 5), arr(1, 4))

print('\n(b) jet_contract, one jet variable, W=1 C=0 K=0')
lens = GroupLengths(P=1, W=1, K=0, C=0)
G = arr(3, 4, 5)
calls = collections.Counter()
real_contract = ct.contract
def spy(s, *ops, **kw):
    calls[s] += 1
    return real_contract(s, *ops, **kw)
ct.contract = spy
for p in (1, 2, 4, 8, 16):
    mu, nu, xi_full, xi_line = arr(p + 1, 7, 3), arr(p + 1, 7, 5), arr(p + 1, 7, 4), arr(2, 7, 4)
    for form in ('loop', 'scan'):
        calls.clear()
        show(f"eta 'PWCa,Caib,PWCb->PWCi' two full jets p={p} {form}",
             lambda a, g, b: jet_contract('PWCa,Caib,PWCb->PWCi', a, g, b, lens=lens, order=(p,), over_orders=form),
             mu, G, nu)
        print(f'      contract calls made while tracing: {sum(calls.values())}  strings: {dict(calls)}')
    calls.clear()
    show(f"mu  'PWCa,Caib,P~WCi->PWCb' leaf of a line p={p} (either form)",
         lambda a, g, x: jet_contract('PWCa,Caib,P~WCi->PWCb', a, g, x, lens=lens, order=(p,), over_orders='scan'),
         mu, G, xi_line)
    print(f'      contract calls made while tracing: {sum(calls.values())}')
    for form in ('loop', 'scan'):
        calls.clear()
        show(f"H   'PWCa,PWCi,PWCb->Caib' three full jets p={p} {form}",
             lambda a, x, b: jet_contract('PWCa,PWCi,PWCb->Caib', a, x, b, lens=lens, order=(p,), over_orders=form),
             mu, xi_full, nu)
        print(f'      contract calls made while tracing: {sum(calls.values())}')

print('\n(b2) two jet variables, order (p, p): both forms loop (PART 2 row 5.4)')
lens2 = GroupLengths(P=2, W=1, K=0, C=0)
for p in (1, 2, 3):
    mu, nu = arr(p + 1, p + 1, 7, 3), arr(p + 1, p + 1, 7, 5)
    calls.clear()
    show(f"eta two full jets, order ({p},{p}) scan",
         lambda a, g, b: jet_contract('PWCa,Caib,PWCb->PWCi', a, g, b, lens=lens2, order=(p, p), over_orders='scan'),
         mu, G, nu)
    print(f'      contract calls made while tracing: {sum(calls.values())}')
ct.contract = real_contract

print('\n(c) traces and backend compiles (jax.monitoring events)')
events = collections.Counter()
jax.monitoring.register_event_duration_secs_listener(lambda name, secs, **kw: events.update([name]))
def report(label):
    short = {k.split('/')[-1]: v for k, v in events.items()}
    print(f'  {label:70} {short}')
    events.clear()
p = 4
mu, nu = arr(p + 1, 7, 3), arr(p + 1, 7, 5)
for form in ('loop', 'scan'):
    f = jax.jit(lambda a, g, b, form=form: jet_contract('PWCa,Caib,PWCb->PWCi', a, g, b, lens=lens, order=(p,),
                                                         over_orders=form))
    events.clear(); f(mu, G, nu).block_until_ready(); report(f'jit wrapper, {form}, p={p}, first call')
    f(mu, G, nu).block_until_ready(); report(f'jit wrapper, {form}, p={p}, second call')
for form in ('loop', 'scan'):
    events.clear()
    jet_contract('PWCa,Caib,PWCb->PWCi', mu, G, nu, lens=lens, order=(p,), over_orders=form).block_until_ready()
    report(f'EAGER jax, {form}, p={p}, first call')
    jet_contract('PWCa,Caib,PWCb->PWCi', mu, G, nu, lens=lens, order=(p,), over_orders=form).block_until_ready()
    report(f'EAGER jax, {form}, p={p}, second call (same shapes)')
events.clear()
contract('WCa,Caib,WCi->WCb', arr(7, 3), G, arr(7, 4)).block_until_ready(); report('EAGER contract, 3 operands, first call')
contract('WCa,Caib,WCi->WCb', arr(7, 3), G, arr(7, 4)).block_until_ready(); report('EAGER contract, same shapes again')
contract('WCa,Caib,WCi->WCb', arr(9, 3), G, arr(9, 4)).block_until_ready(); report('EAGER contract, another W')

print('\n(d) one 3-operand contraction: StableHLO as lowered, and HLO after XLA optimization (CPU)')
f = jax.jit(lambda m, G, x: contract('WCa,Caib,WCi->WCb', m, G, x))
args = (arr(64, 2, 3), arr(2, 3, 4, 5), arr(64, 2, 4))
lowered = f.lower(*args)
text = lowered.as_text()
ops = collections.Counter(re.findall(r'stablehlo\.(\w+)', text))
print('  lowered StableHLO ops:', dict(ops))
for line in text.splitlines():
    if 'dot_general' in line:
        print('    ', line.strip()[:230])
try:
    ctext = lowered.compile().as_text()
    cops = collections.Counter(re.findall(r'= \S+ (\w[\w-]*)\(', ctext))
    print('  after XLA optimization, HLO ops:', dict(cops))
    for line in ctext.splitlines():
        if re.search(r' dot\(|convolution\(', line):
            print('    ', line.strip()[:260])
except Exception as e:
    print('  compiled text not available:', type(e).__name__, e)
