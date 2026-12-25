"""What XLA compiled for one case: a count of the operations in the optimized program, for comparing two cases.

  PYTHONPATH=../proto_lib python hlo_ops.py '<case json>' [out.txt]
"""
import collections, json, re, sys
import measure, rules, kernels
import problem as problem_module

given = json.loads(sys.argv[1])
c = problem_module.full_case(given)
measure.start_jax()
import jax
rules.set_hooks(c['first_pair'], c['carrier'], c['form'], c['sites'])
fn, args = measure.prepare(c, {}, lambda name: None)
compiled = jax.jit(fn).lower(*args).compile()
text = compiled.as_text()
if len(sys.argv) > 2:
    open(sys.argv[2], 'w').write(text)
ops = collections.Counter(re.findall(r'=\s*(?:\S+\s+)?([a-z][a-z\-_]+)\(', text))
mem = compiled.memory_analysis()
print(json.dumps(dict(chunk=c['chunk'], n_chunks=c['n_chunks'], temp=mem.temp_size_in_bytes, lines=text.count('\n'),
                      ops=dict(ops.most_common(40)))))
