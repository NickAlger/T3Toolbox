"""The -v logs' subtest labels before and after R12, the 'before' renamed by the list: equal multisets per node?"""
import re, sys, collections
sys.path.insert(0, '/home/nick/repos/T3Toolbox/dev/graded_messages/implementation/k6/partR_records/tools')
sys.argv = [sys.argv[0]] + sys.argv[1:]
import importlib.util
spec = importlib.util.spec_from_file_location('tally', sys.argv[3]); src = open(sys.argv[3]).read().split('a, b = read')[0]
ns = {}; exec(src, ns); read = ns['read']
a, b = read(sys.argv[1]), read(sys.argv[2])
def rename(label):
    for old in ('derivatives_to_taylor', 'taylor_to_derivatives', 'data_block_norms', 'rescale_direction', 'rescale_coordinates'):
        label = re.sub(r"function='%s((, the length an array)?/(probe|apply) )" % old, lambda m: "function='%s_%s%s" % (m.group(3), old, m.group(1)), label)
    for o, n in (("'data_block_norms/entries ()'", "'entries_data_block_norms ()'"),
                 ("'rescale_coordinates, no jets/probe'", "'probe_rescale_coordinates, no jets'"),
                 ("'data_block_norms, no jets/apply'", "'apply_data_block_norms, no jets'"),
                 ("case='derivatives_to_taylor'", "case='probe_derivatives_to_taylor'"),
                 ("case='taylor_to_derivatives'", "case='probe_taylor_to_derivatives'"),
                 ("case='data_block_norms'", "case='probe_data_block_norms'"),
                 ("case='rescale_direction, a jax length'", "case='probe_rescale_direction, a jax length'"),
                 ("case='rescale_direction, mixed data'", "case='probe_rescale_direction, mixed data'"),
                 ("case='rescale_direction, one jax length of two'", "case='apply_rescale_direction, one jax length of two'"),
                 ("case='rescale_coordinates, mixed scales'", "case='probe_rescale_coordinates, mixed scales'")):
        label = label.replace(o, n)
    return label
for n in sorted(set(a) | set(b)):
    ra = collections.Counter({(k[0], rename(k[1])): v for k, v in a[n].items()})
    print(n.split('::', 1)[1], 'equal after the renames' if ra == b[n] else 'DIFFER: %s | %s' % (ra - b[n], b[n] - ra))
