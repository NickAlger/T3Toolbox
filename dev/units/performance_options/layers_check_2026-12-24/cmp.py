import json, sys
runs = [json.loads(l) for l in open(sys.argv[1])]
for tag in dict.fromkeys(r['tag'] for r in runs):
    for r in runs:
        if r['tag'] == tag:
            w = r['rows']
            print('%-22s %-8s' % (tag, r['layout']), ' | '.join('f %.10e ls %s a %.2g rho %.3f srel %.2f' % (
                x['objective'], '-' if x['ls_steps'] is None else int(x['ls_steps']), x['alpha'] or 0, x['rho'] or 0, x['step_rel'] or 0) for x in w[:2]))
