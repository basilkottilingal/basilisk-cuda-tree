#!/usr/bin/env python3
"""compare.py dimension ref own tolerance: the cells must be the same, and the
values too up to the tolerance."""
import sys
dim, tol = int(sys.argv[1]), float(sys.argv[4])
A, B = [[l.split() for l in open(f)] for f in sys.argv[2:4]]
bad = [0]*40; worst = [0.]*40; first = {}
ok = len(A) == len(B)
if not ok: print("lines", len(A), len(B))
for n, (a, b) in enumerate(zip(A, B)):
    if a == b: continue
    if a[0] == '#' or b[0] == '#':
        if a[1] == 'step':
            print("mesh:", a, b); ok = False
        continue
    if a[:5 + dim] != b[:5 + dim]:
        print("cell:", n, a[:8], b[:8]); ok = False; break
    for c in range(5 + dim, len(a)):
        d = abs(float(a[c]) - float(b[c]))
        if not d <= tol*max(1., abs(float(a[c]))):
            bad[c] += 1; first.setdefault(c, (n + 1, a[:5 + dim], a[c], b[c])); ok = False
        worst[c] = max(worst[c], d if d == d else 1e30)
print("largest difference %.1e" % max(worst), "" if ok else "FAILED")
for c in first: print("  value", c - 5 - dim, "bad", bad[c], "worst %.1e" % worst[c], first[c])
sys.exit(not ok)
