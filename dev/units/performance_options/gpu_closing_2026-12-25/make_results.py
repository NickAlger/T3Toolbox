"""Writes RESULTS.md: results_text.md with the tables of tables.py put in.   python3 make_results.py"""
import re, subprocess, sys
def t(m): return subprocess.run([sys.executable, 'tables.py', m[1]], capture_output=True, text=True, check=True).stdout.strip()
open('RESULTS.md', 'w').write(re.sub(r'\{\{(.*?)\}\}', t, open('results_text.md').read()))
