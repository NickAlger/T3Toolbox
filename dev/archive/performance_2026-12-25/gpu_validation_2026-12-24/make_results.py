"""Writes RESULTS.md: the text below with the tables of tables.py put in.   python3 make_results.py"""
import re, subprocess, sys
def t(m): return subprocess.run([sys.executable, 'tables.py'] + m[1].split(), capture_output=True, text=True, check=True).stdout.strip()
open('RESULTS.md', 'w').write(re.sub(r'\{\{(.*?)\}\}', t, open('results_text.md').read()))
