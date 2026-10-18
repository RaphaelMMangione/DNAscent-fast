#exact comparison of two .detect(.gz) files: the multiset of read blocks (header + lines) must be identical, '#' lines ignored
import sys, gzip, hashlib, collections
def blocks(p):
    op = gzip.open if p.endswith('.gz') else open
    c = collections.Counter(); cur = None; n = 0
    for line in op(p, 'rt'):
        if line[0] == '#': continue
        if line[0] == '>':
            if cur is not None: c[hashlib.md5(cur.encode()).digest()] += 1
            cur = line; n += 1
        else: cur += line
    if cur is not None: c[hashlib.md5(cur.encode()).digest()] += 1
    return c, n
a, na = blocks(sys.argv[1]); b, nb = blocks(sys.argv[2])
print(f'{sys.argv[1]}: {na} reads; {sys.argv[2]}: {nb} reads; ' + ('IDENTICAL' if a == b else f'DIFFERENT ({sum((a - b).values())} blocks only in the first, {sum((b - a).values())} only in the second)'))
