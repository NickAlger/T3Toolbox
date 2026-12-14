"""Census for lane M6: per-file counts of what the redesign touches, in tests/, examples/, docs/, the dry port."""
import os, re, sys, csv, collections

ROOT = '/home/nick/repos/T3Toolbox'
AREAS = ['tests', 'examples', 'docs', 'dev/dry_port_t3polynomial']
EXTS = ('.py', '.md', '.rst', '.txt')

P = collections.OrderedDict([
    ('T3Variations', r'(?<![U\w])T3Variations\b'),
    ('UT3Variations', r'\bUT3Variations\b'),
    ('UT3VariationsMasks', r'\bUT3VariationsMasks\b'),
    ('T3FrameWeights', r'(?<![U\w])T3FrameWeights\b'),
    ('UT3FrameWeights', r'\bUT3FrameWeights\b'),
    ('absorb_weights', r'absorb_weights'),
    ('weighted_inner', r'weighted_inner'),
    ('weighted_norm', r'weighted_norm'),
    ('SharedGeometry', r'\bSharedGeometry\b'),
    ('shared_manifold', r'\bshared_manifold\b'),
    ('shared_corewise', r'\bshared_corewise\b'),
    ('UNIFORM_MANIFOLD', r'\bUNIFORM_MANIFOLD\b'),
    ('UNIFORM_COREWISE', r'\bUNIFORM_COREWISE\b'),
    ('.project(', r'\.project\('),
    ('.project_oblique(', r'\.project_oblique\('),
    ('.frame(', r'\.frame\('),
    ('.retract(', r'\.retract\('),
    ('.inner( (not np)', r'(?<!np)(?<!jnp)(?<!xnp)\.inner\('),
    ('.norm( (not linalg)', r'(?<!linalg)\.norm\('),
    ('corewise_inner', r'corewise_inner'),
    ('corewise_norm', r'corewise_norm'),
    ('corewise_equal', r'corewise_equal'),
    ('include_shift', r'include_shift'),
    ('squash_tails', r'squash_tails'),
    ('orthogonal_representations', r'\bu?t3(svd)?_orthogonal_representations'),
    ('Frame.from_t3', r'Frame\.from_t3\b|frame\w*\.from_t3\b'),
    ('frame.to_t3()', r'\b\w*(frame|Frame|F)\w*\.to_t3\('),
    ('consistency_residual', r'consistency_residual'),
    ('is_consistent', r'\bis_consistent\b|\.is_consistent\('),
    ('probe/apply/entries_transpose', r'(probe|apply|entries)_transpose'),
    ('Vc=', r'\bVc\s*='),
    ('left/right_ranks', r'\b(left|right)_ranks\b'),
    ('left/right_tt_cores', r'\b(left|right)_tt_cores\b'),
    ('frame store index', r'\.data\[[23]\]|\b(left|right)\w*\[|\b[LR]\[|\bfr\w*\[[23]\]'),
    ('corewise_frame', r'\bu?t3_corewise_frame\b'),
    ('T3 corewise methods', r'_corewise_(tangent|transpose|hessian)\b'),
    ('variation (identifier)', r'[Vv]ariation'),
])
RX = {k: re.compile(v) for k, v in P.items()}

rows = []
for area in AREAS:
    for dp, dn, fn in os.walk(os.path.join(ROOT, area)):
        dn[:] = [d for d in dn if d not in ('__pycache__', '_build')]
        for f in sorted(fn):
            if not f.endswith(EXTS):
                continue
            path = os.path.join(dp, f)
            text = open(path, encoding='utf-8', errors='replace').read()
            c = {k: len(r.findall(text)) for k, r in RX.items()}
            rows.append((os.path.relpath(path, ROOT), text.count('\n'), c))

keys = list(P)
out = os.path.join(os.path.dirname(__file__), 'm6_census.csv')
with open(out, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['file', 'lines'] + keys + ['total_excl_variation'])
    for p, n, c in rows:
        tot = sum(v for k, v in c.items() if k != 'variation (identifier)')
        w.writerow([p, n] + [c[k] for k in keys] + [tot])

def group(p):
    if p.startswith('tests/'):
        return 'tests'
    if p.startswith('examples/howdoi'):
        return 'examples/howdoi'
    if p.startswith('examples'):
        return 'examples'
    if p.startswith('docs/howdoi'):
        return 'docs/howdoi'
    if p.startswith('docs/contributor'):
        return 'docs/contributor'
    if p.startswith('docs'):
        return 'docs'
    return 'dry_port'

tot = collections.defaultdict(lambda: collections.Counter())
files_hit = collections.defaultdict(lambda: collections.Counter())
for p, n, c in rows:
    g = group(p)
    for k, v in c.items():
        tot[g][k] += v
        if v:
            files_hit[g][k] += 1
groups = ['tests', 'examples', 'examples/howdoi', 'docs', 'docs/howdoi', 'docs/contributor', 'dry_port']
print('| pattern | ' + ' | '.join(groups) + ' | all | files hit |')
print('|---|' + '---|' * (len(groups) + 2))
for k in keys:
    allv = sum(tot[g][k] for g in groups)
    fh = sum(files_hit[g][k] for g in groups)
    print(f'| `{k}` | ' + ' | '.join(str(tot[g][k]) for g in groups) + f' | {allv} | {fh} |')
print()
rows.sort(key=lambda r: -sum(v for k, v in r[2].items() if k != 'variation (identifier)'))
print('top files (excluding the variation count):')
for p, n, c in rows[:60]:
    t = sum(v for k, v in c.items() if k != 'variation (identifier)')
    top = ', '.join(f'{k}:{v}' for k, v in sorted(c.items(), key=lambda kv: -kv[1]) if v)[:200]
    print(f'{t:5d} {n:6d} {p}  [{top}]')
