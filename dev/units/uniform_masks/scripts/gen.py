"""Text of the signature tables of a uniform frame, its masks and coordinates, with straight columns: frame(), masks(), coords(), and replace_def()."""
import textwrap
def frame(d='(d,)+C', D='nD', U='nU', L='rL', R='rR', N='N', m=None, new=False, space=None):
    """the four stores' lines; m = the masks' letter prefix (None: no real=); index letters as the sizes"""
    rows=[('down_tucker_supercore',(D,N),lambda p:'(%s[i], %s[i])'%(p[0],p[4])),
          ('up_tt_supercore',(L,U,R),lambda p:'(%s[i], %s[i], %s[i+1])'%(p[2],p[1],p[3])),
          ('left_tt_supercore',(L,D,L),lambda p:'(%s[i], %s[i], %s[i+1])'%(p[2],p[0],p[2])),
          ('right_tt_supercore',(R,D,R),lambda p:'(%s[i], %s[i], %s[i+1])'%(p[3],p[0],p[3]))]
    return _tab([(n, "shape='%s+(%s)'"%(d,', '.join(s)), None if m is None else "real='%s'"%r(m)) for n,s,r in rows],'NDArray')
def masks(d='d', D='nD', U='nU', L='rL', R='rR', m=('mnD','mnU','mrL','mrR'), C='+C'):
    e=lambda b:'(%s,)'%d if not b else '(%s+1,)'%d
    return _tab([(n,"tags='HOST bool', shape='%s%s+(%s,)'"%(e(b),C,w),"value='%s'"%v) for n,b,w,v in
        zip(('down_mask','up_mask','frame_left_mask','frame_right_mask'),(0,0,1,1),(D,U,L,R),m)],'NDArray')
def _tab(rows,t):
    a=max(len(r[0]) for r in rows)+3; b=max(len(r[1]) for r in rows)+2
    return ''.join("Annotated[%s, Spec(%s%s%s)],\n"%(t,("name='%s',"%n).ljust(a+6), s if q is None else (s+',').ljust(b), q or '') for n,s,q in rows)
def coords(S='K+C', d='(d,)', D='nD',U='nU',L='rL',R='rR',N='N', m=None):
    return _tab([('V',"shape='%s+%s+(%s, %s)'"%(d,S,U,N), None if m is None else "real='(%s[i], %s[i])'"%(m[1],m[4])),
                 ('H',"shape='%s+%s+(%s, %s, %s)'"%(d,S,L,D,R), None if m is None else "real='(%s[i], %s[i], %s[i+1])'"%(m[2],m[0],m[3]))],'NDArray')
ind=lambda s,n: textwrap.indent(s,' '*n)
def arg(name,block,prop=None,note=''):
    if prop is None: return '        %s: Tuple[\n%s        ],%s\n'%(name,ind(block,12),note)
    return '        %s: Annotated[\n            Tuple[\n%s            ],\n            Spec(%s)\n        ],%s\n'%(name,ind(block,16),prop,note)
def ret(*blocks):
    """blocks: (block, prop or None, note)"""
    if len(blocks)==1:
        b,p,_=blocks[0]
        return 'Tuple[\n%s]'%ind(b,4) if p is None else 'Annotated[\n    Tuple[\n%s    ],\n    Spec(%s)\n]'%(ind(b,8),p)
    out='Tuple[\n'
    for b,p,note in blocks:
        if b.startswith('Annotated') and p is None and b.count('\n')==1 and note=='LEAF': out+='    '+b; continue
        out+=('    Tuple[\n%s    ],%s\n'%(ind(b,8),note)) if p is None else ('    Annotated[\n        Tuple[\n%s        ],\n        Spec(%s)\n    ],%s\n'%(ind(b,12),p,note))
    return out+']'
SHAPE="        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],\n"
RSHAPE=("Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],\n",None,'LEAF')
ML=('mnD','mnU','mrL','mrR','N')
def replace_def(path,name,text):
    import re
    s=open(path).read(); i=s.index('def %s('%name)
    m=re.compile(r'^(def |class |# -{20,}|@|[A-Z_]+ *=)',re.M).search(s,i+4); j=m.start() if m else len(s)
    open(path,'w').write(s[:i]+(text.rstrip('\n')+'\n\n\n' if text else '')+s[j:])
def append(path,text):
    s=open(path).read().rstrip('\n'); open(path,'w').write(s+'\n\n\n'+text.rstrip('\n')+'\n')
