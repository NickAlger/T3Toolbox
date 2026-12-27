import sys
def apply(edits):
    bad=0
    for p,items in edits.items():
        s=open(p).read()
        for it in items:
            a,b=it[0],it[1]; k=it[2] if len(it)>2 else 1
            c=s.count(a)
            if c!=k: print('COUNT',c,'!=',k,p,repr(a[:110])); bad+=1; continue
            s=s.replace(a,b)
        open(p,'w').write(s)
    print('bad',bad)
