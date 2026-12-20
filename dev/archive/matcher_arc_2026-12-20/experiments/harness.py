"""Tiny harness for the 'plausible mistake' experiments. Fixed seeds, numpy only, tiny arrays."""
import traceback, os, re, numpy as np
ROOT = '/home/nick/repos/T3Toolbox/'
RESULTS = []
def rel(p): return p.replace(ROOT, '') if p.startswith(ROOT) else '.../' + '/'.join(p.split('/')[-3:])
def run(group, label, fn, names, oracle=None):
    """fn(): the mistaken call. names: regex of words that would show the message names the user's wrong argument.
    oracle(result)->str|None : returns a description if the silent result is wrong (None if right/unknown)."""
    rec = dict(group=group, label=label)
    try:
        out = fn()
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)
        inner = tb[-1]
        mine = [f for f in tb if f.filename.startswith(ROOT + 't3toolbox')]
        rec.update(outcome='raises', exc=type(e).__name__, msg=str(e).replace('\n', ' | ')[:230], depth=len(tb) - 1,
                   innermost='%s:%s' % (rel(inner.filename), inner.name),
                   innermost_lib=('%s:%s' % (rel(mine[-1].filename), mine[-1].name)) if mine else '-',
                   names_arg=bool(re.search(names, str(e))))
    else:
        shape = getattr(out, 'shape', None)
        if shape is None and isinstance(out, (tuple, list)):
            try: shape = [tuple(getattr(o, 'shape', ())) for o in out][:3]
            except Exception: shape = '?'
        wrong = oracle(out) if oracle else None
        rec.update(outcome='SILENT', result_shape=str(shape), wrong=wrong if wrong else 'not wrong/unknown', msg='')
    RESULTS.append(rec); return rec
def dump():
    for r in RESULTS:
        if r['outcome'] == 'raises':
            print('[%s] %s\n   RAISES %s depth=%d innermost=%s | innermost-in-t3toolbox=%s | names-arg=%s\n   msg: %s' % (
                r['group'], r['label'], r['exc'], r['depth'], r['innermost'], r['innermost_lib'], r['names_arg'], r['msg']))
        else:
            print('[%s] %s\n   SILENT result_shape=%s | %s' % (r['group'], r['label'], r['result_shape'], r['wrong']))
