"""Heuristic classification of raise sites by message text. Reads inventory.json (run inventory.py --dump first)."""
import json, re, collections, ast
rows = json.load(open('/home/nick/repos/T3Toolbox/dev/validator/tools/inventory.json'))
CATS = [  # (name, regex on message+function) first match wins
 ('not-implemented / unsupported', r'^$NIE'),
 ('same-frame / same-tangent-space', r'same frame|same tangent|tangent space|frames? (differ|are not|must)'),
 ('numerical precondition (orthogonality/gauge/minimal rank)', r'orthogonal|gauge|gauged|numerically|minimal rank|orthonormal|safety'),
 ('host-numpy-vs-jax placement / mask guard', r'host|static|traced|tracer|jax array.*mask|mask.*(jax|numpy)'),
 ('rank-mask structure (uniform masks)', r'mask'),
 ('dtype (integer/bool)', r'dtype|integer array|must be an integer|boolean|bool\b'),
 ('option string / enum', r"unknown|must be one of|one of |'left'|'right'|not a valid|invalid .*(kind|name|mode|option|method|geometry)|expected one of|unrecognized"),
 ('jet order / jet axes', r'jet|order'),
 ('container kind (tuple/list vs array; ragged vs packed)', r'ragged|packed|tuple or a list|is one array|container|a tuple|not a sequence|must be a (tuple|list|sequence)|sequence of|got a %s|type\(|is not an? (array|ndarray|tuple|list)|must be an? (array|ndarray)'),
 ('sequence length (len=d, d+1)', r'len\(|length|one array per mode|expected %d, got|d \+ 1|d\+1|has %d (cores|arrays|sizes)|number of (cores|modes|arrays)'),
 ('batch/stack-shape agreement or broadcast', r'stack|batch|broadcast|leading|(?-i:\b[WCK]\b)'),
 ('shared-factor groups (sharing)', r'shar|group'),
 ('rank / bond consistency (T3, frame, variations)', r'rank|bond|\brL|\brR|inconsistent|mismatch|consistent|does not match|must match|edge'),
 ('mode size / shape agreement', r'mode size|shape|\bN_?i|width|size'),
 ('ndim / number of axes', r'ndim|axes|dimension|\bd >= 1|at least|no mode|empty'),
 ('scalar parameter integer-ness / range', r'>=|<=|positive|nonneg|non-neg|integer|range|\bint\b|must be (>|<)|float|tol'),
 ('optimizer/fitting option & protocol conformance', r'optimi|callback|regulariz|kind|geometry|protocol|hessian|step|tr_|cg|newton|line search'),
]
def classify(r):
    f, kind, name, ln, fn, msg, sp = r
    text = (msg + ' ' + fn).lower() if True else ''
    if name == 'NotImplementedError': return 'not-implemented / unsupported'
    if name in ('RuntimeError','re-raise','_Underdetermined','AttributeError','KeyError','IndexError','<expr>','inconsistent') and not msg:
        return 'control-flow / re-raise / other'
    for cat, rx in CATS[1:]:
        if re.search(rx, msg, re.I): return cat
    return 'other / unclassified (message not a literal)'
cnt = collections.Counter(); ex = collections.defaultdict(list)
for r in rows:
    if r[1] != 'raise': continue
    c = classify(r); cnt[c] += 1; ex[c].append(r)
tot = sum(cnt.values())
print('RAISE SITES: %d' % tot)
for c, n in cnt.most_common():
    spans = sorted(r[6] for r in ex[c]); print('\n## %s: %d  (if+raise lines: median %d, mean %.1f)' % (c, n, spans[len(spans)//2], sum(spans)/len(spans)))
    for f, k, name, ln, fn, msg, sp in ex[c][:4]:
        print('   %s:%d [%s] %s  %s' % (f, ln, name, fn, msg[:110].replace('\n',' ')))
json.dump({c: [(r[0], r[4], r[5], r[3], r[6]) for r in v] for c, v in ex.items()}, open('/home/nick/repos/T3Toolbox/dev/validator/tools/categories.json','w'))
