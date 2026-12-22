import json,glob,collections,os
a,b=collections.Counter(),collections.Counter()
for f in glob.glob(os.environ['MASKWATCH']+'/*.json'):
    s,o=json.load(open(f)); a.update(s); b.update({k:v[0] for k,v in o.items()})
for k,v in a.most_common(): print('%7d %s'%(v,k))
print(); fs=collections.defaultdict(lambda:[0,set()])
for k,v in b.items():
    kind,who,what=k.split(' | '); fs[(kind,who.split('.')[-1] if 0 else who.replace('t3toolbox.',''))][0]+=v; fs[(kind,who.replace('t3toolbox.',''))][1].add(what)
for (kind,who),(n,w) in sorted(fs.items()): print('%5d  %-44s %-62s %s'%(n,kind,who[-62:],sorted(w)[0][:80]))
print(len({w for _,w in fs}),'functions')
