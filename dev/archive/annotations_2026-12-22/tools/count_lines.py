import re,glob,collections
n=collections.Counter(); per=collections.Counter(); odd=collections.defaultdict(list)
for f in sorted(glob.glob('t3toolbox/**/*.py',recursive=True)):
    for k,l in enumerate(open(f),1):
        if 'elm_shape=' not in l or '>>>' in l: continue
        uniform='Annotated[NDArray' in l or 'supercore' in l or 'mask' in l
        if 'RaggedOrUniform' in l: n['either form (stays)']+=1; continue
        if not uniform or 'Sequence[NDArray]' in l or 'Tuple[NDArray' in l: n['ragged (stays)']+=1; continue
        m=re.search(r"elm_shape='([^']*)'",l)
        if not m: continue
        n['uniform mask lines' if 'HOST bool' in l else 'uniform array lines']+=1; per[f[10:]]+=1
        t=m[1][m[1].rfind('(',0,len(m[1])):] if '(' in m[1] else m[1]
        if not re.fullmatch(r"\((?:[A-Za-z_]+\[i(?:\+1)?\],? ?)+\)",t): odd[t].append('%s:%d'%(f[10:],k))
print(dict(n)); print(len(per),'files:',per.most_common(9)); print('last terms that are not plain letters:',len(odd),'in',sum(map(len,odd.values())),'lines')
for t,w in sorted(odd.items(),key=lambda x:-len(x[1]))[:22]: print('  %3d %-40s %s'%(len(w),t[:40],w[0]))
