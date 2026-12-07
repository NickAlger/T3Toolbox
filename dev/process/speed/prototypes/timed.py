"""Run a command; write each output line prefixed with seconds since start; print a phase summary for sphinx."""
import subprocess, sys, time
out = sys.argv[1]; cmd = sys.argv[2:]
t0 = time.time(); marks = {}
with open(out, 'w') as f:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        t = time.time() - t0
        f.write('%8.1f %s' % (t, line))
        for key in ('updating environment', 'reading sources', 'looking for now-outdated', 'pickling environment',
                    'checking consistency', 'preparing documents', 'writing output', 'generating indices',
                    'copying static', 'dumping search index', 'build succeeded', 'build finished', 'WARNING', 'ERROR',
                    '[AutoAPI]'):
            if key in line:
                marks.setdefault(key, [t, t, 0]); marks[key][1] = t; marks[key][2] += 1
    code = p.wait()
total = time.time() - t0
print('exit %d total %.1f s' % (code, total))
for k, (a, b, n) in sorted(marks.items(), key=lambda kv: kv[1][0]):
    print('  %-26s first %7.1f  last %7.1f  lines %d' % (k, a, b, n))
