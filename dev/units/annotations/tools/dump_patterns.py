import pkgutil,importlib,inspect,sys,json,t3toolbox
from t3toolbox.backend.base import type_patterns as tp
out={}
def add(q,f):
    f=getattr(f,'__func__',f)
    if isinstance(f,property): f=f.fget
    if not inspect.isfunction(f) or not f.__module__.startswith('t3toolbox'): return
    try: pats,objs=tp._read_signature(f)
    except SyntaxError as e: out[q]='SyntaxError '+str(e)[:80]; return
    r={k:p.text for k,p in pats.items()}
    r.update({k+'/'+o.cls.__name__+str(o.alone)+str(o.marked):p.text for k,v in objs.items() for o,p in v})
    if r: out[q]=r
for m in pkgutil.walk_packages(t3toolbox.__path__,'t3toolbox.'):
    mod=importlib.import_module(m.name)
    for n,v in list(vars(mod).items()):
        if inspect.isclass(v) and v.__module__==mod.__name__:
            for k,w in vars(v).items(): add(mod.__name__+':'+n+'.'+k,w)
        elif getattr(v,'__module__','')==mod.__name__: add(mod.__name__+':'+n,v)
json.dump(out,open(sys.argv[1],'w'),indent=0,sort_keys=True); print(len(out),'functions with patterns')
