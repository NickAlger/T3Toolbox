import pkgutil,importlib,inspect,collections,t3toolbox
from t3toolbox.backend.base import type_patterns as tp
def letters(p):
    b=p.body; out=set()
    if type(b) is tp.Parts:
        for q in b.patterns: out|=letters(q)
    elif type(b) is tp.Alternatives:
        for q in b.members: out|=letters(q)
    elif type(b) is tp.Leaf and b.keyword=='elm_shape' and 'uniform' in p.tags and b.expr and type(b.expr[-1]) is tp.Axes:
        out={a.name for a in b.expr[-1].axes if type(a) is tp.Axis and a.index and a.index[0]=='i'}
    return out
rows={}; uni=0
def add(q,f):
    global uni
    f=getattr(f,'__func__',f); f=f.fget if isinstance(f,property) else f
    if not inspect.isfunction(f) or not f.__module__.startswith('t3toolbox') or q in rows: return
    try: pats,objs=tp._read_signature(f)
    except SyntaxError: return
    per={k:letters(p) for k,p in pats.items()}
    for k,v in objs.items():
        for o,p in v: per[k]=per.get(k,set())|letters(p)
    per={k:v for k,v in per.items() if v}
    if per: uni+=1
    sh=set()
    ks=list(per)
    for i,a in enumerate(ks):
        for b in ks[i+1:]:
            if per[a]&per[b]: sh.add((a,b))
    if sh: rows[q]=(sh,per)
for mm in pkgutil.walk_packages(t3toolbox.__path__,'t3toolbox.'):
    mod=importlib.import_module(mm.name)
    for n,v in list(vars(mod).items()):
        if getattr(v,'__module__','')!=mod.__name__: continue
        if inspect.isclass(v):
            for k,w in vars(v).items(): add(mod.__name__[10:]+':'+n+'.'+k,w)
        else: add(mod.__name__[10:]+':'+n,v)
print('functions with a uniform argument',uni,'| two or more under shared letters',len(rows)); c=collections.Counter()
FR={'frame','frame_data','x','data','theta','point','self'}; CO={'coordinates','centers','core_directions','directions','g','v','p','frame_centers','xc','masks'}
for q,(sh,per) in rows.items():
    only={l for a,b in sh for l in per[a]&per[b]}
    c['only the mode size N' if only=={'N'} else 'rank letters']+=1
print(dict(c)); k=collections.Counter(tuple(sorted(p)) for q,(sh,_) in rows.items() for p in sh); print(k.most_common(22))
