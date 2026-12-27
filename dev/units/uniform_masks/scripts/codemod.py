import ast,glob,sys,re
INS={'ufv_apply_frame_masks':1,'ut3frame_to_t3frame':1,'ut3tangent_to_t3tangent':2,'ufv_frame_orthogonality_residual':1,'ufv_centers_consistency_residual':2,
'ufv_lift_factors':2,'ufv_tied_lift_factors':2,'ufv_shared_frame_data':2,'utv_orthogonal_gauge_projection':2,'utv_oblique_gauge_projection':2,'utv_gauge_residual':2}
KEEP={'ufv_coordinate_shapes','utv_unstack_tangent_stack'}
LIFT={'utv_corewise_lift','utv_corewise_lift_transpose'}
PROJ='utv_project_ut3_onto_tangent_space'
def split(t,e,k):
    """source texts (arrays, shape, masks) of an expression that is a .data tuple; k arrays"""
    if isinstance(e,ast.Attribute) and e.attr=='data' and re.fullmatch(r'[\w.\[\]]+',t):
        b=t[:-5]; return (b+'.supercores',b+'.shape',b+'.masks.data')
    if isinstance(e,ast.Tuple) and len(e.elts)==k+2 and not any(isinstance(x,ast.Starred) for x in e.elts): return None
    if re.fullmatch(r'[\w.\[\]]+',t): return ('%s[:%d]'%(t,k),'%s[%d]'%(t,k),'%s[%d]'%(t,k+1))
    return False
ALL=set(INS)|KEEP|LIFT|{PROJ}
def name(n): return n.func.attr if isinstance(n.func,ast.Attribute) else getattr(n.func,'id',None)
def run(files,skip_defs=()):
    odd=[]
    for f in files:
        s=open(f).read()
        if not any(n in s for n in ALL): continue
        while True:
            tree=ast.parse(s); off=[0]; B=s.encode()
            for l in B.split(b'\n'): off.append(off[-1]+len(l)+1)
            pos=lambda l,c:off[l-1]+c
            txt=lambda n:B[pos(n.lineno,n.col_offset):pos(n.end_lineno,n.end_col_offset)].decode()
            todo=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and name(n) in ALL]
            inner=[n for n in todo if not any(m is not n and isinstance(m,ast.Call) and name(m) in ALL for m in ast.walk(n))]
            if not inner: break
            n=inner[0]; nm=name(n); a=n.args; edits=[]; why=None
            fend=pos(n.func.end_lineno,n.func.end_col_offset)
            if not a: why='no positional'
            elif any(isinstance(x,ast.Starred) for x in a): why='starred'
            else:
                def sp(x,k):
                    r=split(txt(x),x,k)
                    if r is None:
                        E=[txt(y) for y in x.elts]; r=('('+', '.join(E[:k])+')',E[k],E[k+1])
                    return r
                e=a[0]; r=sp(e,4)
                if r is False: why='arg '+txt(e)[:90]
                elif nm in KEEP: edits=[(e,r[0])]
                elif nm in INS:
                    k=INS[nm]
                    if len(a)>=k:
                        last=a[k-1]; edits=([(e,r[0])] if k>1 else [])+[(last,(r[0] if k==1 else txt(last))+', '+r[1]+', '+r[2])]
                    else: edits=[(e,r[0]+', shape=%s, frame_masks=%s'%(r[1],r[2]))]
                elif nm in LIFT:
                    if len(a)!=3: why='args'
                    else: edits=[(a[0],None),(a[2],txt(a[2])+', '+r[1]+', '+r[2])]
                else:
                    q=sp(a[1],2) if len(a)>1 else False
                    if q is False: why='x '+(txt(a[1])[:80] if len(a)>1 else '')
                    else: edits=[(e,r[0]),(a[1],q[0]+', '+r[1]+', '+r[2]+', '+q[2])]
            out=[]
            for m,z in edits:
                if z is None: out.append((pos(m.lineno,m.col_offset),pos(a[1].lineno,a[1].col_offset),''))
                else: out.append((pos(m.lineno,m.col_offset),pos(m.end_lineno,m.end_col_offset),z))
            out.append((fend,fend,'__DONE'))
            if why: odd.append((f,n.lineno,nm,why))
            for i,j,z in sorted(out,reverse=True): B=B[:i]+z.encode()+B[j:]
            s=B.decode()
        s=s.replace('__DONE','')
        ast.parse(s); open(f,'w').write(s)
    return odd
