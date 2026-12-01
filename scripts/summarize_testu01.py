"""Summarise TestU01 battery output files: flagged runs, hard failures, pooled KS over all p-values."""
import re, sys, glob, collections
from scipy.stats import kstest
def pvals(path):
    out = []
    for l in open(path, errors='ignore'):
        m = re.search(r'p-value of test\s*:\s*(.*)', l)
        if not m: continue
        t = m.group(1).replace('*', '').strip()
        t = t.replace('eps1', '1e-15').replace('eps', '1e-300')
        out.append(1 - float(t.split('-', 1)[1]) if t.startswith('1 -') else float(t.split()[0]))
    return out
def summ(path):
    t = open(path, errors='ignore').read()
    if 'Summary results' not in t: return None
    sec = t.split('Summary results')[1].split('All other')[0]; res = []
    for l in sec.splitlines():
        m = re.match(r'^\s+\d+\s+(.*?)\s+((?:1 - )?(?:eps1?|[0-9.]+(?:e[-+]?\d+)?))\s*$', l)
        if not m: continue
        v = m.group(2).replace('eps1', '1e-15').replace('eps', '1e-300')
        res.append((m.group(1).split()[0], 1 - float(v[4:]) if v.startswith('1 -') else float(v)))
    return res
for pat in sys.argv[1:]:
    fs = sorted(glob.glob(pat)); T = collections.Counter(); fl = hard = 0; allp = []
    for f in fs:
        L = summ(f) or []; fl += bool(L); hard += any(min(p, 1 - p) < 1e-6 for _, p in L); allp += pvals(f)
        for n, p in L: T[n] += 1
    print(f"{pat}: runs {len(fs)}, flagged {fl}, hard {hard}, pooled KS {kstest(allp, 'uniform').pvalue:.2g}  {dict(T)}")
