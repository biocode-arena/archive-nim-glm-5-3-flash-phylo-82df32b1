#!/usr/bin/env python3
"""Dev-only Robinson-Foulds checker (no external deps)."""
import sys, re

def parse_newick(path):
    s = open(path).read()
    # strip branch lengths and keep labels; handle simple quotes
    pos = [0]
    def ws():
        while pos[0] < len(s) and s[pos[0]] in ' \t\r\n':
            pos[0] += 1
    def token():
        ws()
        if s[pos[0]] == "'":
            j = s.index("'", pos[0]+1)
            t = s[pos[0]+1:j]; pos[0] = j+1
            return t
        j = pos[0]
        while j < len(s) and s[j] not in '(),:\r\n':
            j += 1
        t = s[pos[0]:j].strip()
        pos[0] = j
        return t
    def node():
        ws()
        c = s[pos[0]]
        if c == '(':
            pos[0] += 1
            children = [node()]
            while True:
                ws()
                if s[pos[0]] == ',':
                    pos[0] += 1
                    children.append(node())
                else:
                    break
            ws()
            assert s[pos[0]] == ')', s[pos[0]:pos[0]+20]
            pos[0] += 1
            label = token()
            if pos[0] < len(s) and s[pos[0]] == ':':
                token()  # length (discard)
            return (label, children)
        else:
            label = token()
            if pos[0] < len(s) and s[pos[0]] == ':':
                token()
            return (label, [])
    root = node()
    return root

def leaves(tree, out):
    lab, ch = tree
    if not ch:
        out.append(lab)
    for c in ch:
        leaves(c, out)

def splits(tree, idx):
    # returns set of frozensets of leaf-indices for non-trivial splits of unrooted tree
    splits_set = set()
    n = len(idx)
    def post(nd):
        lab, ch = nd
        if not ch:
            m = 1 << idx[lab]
            return m, False
        masks = []
        alltrivial = True
        tot = 0
        for c in ch:
            m, triv = post(c)
            masks.append(m)
            if not triv:
                alltrivial = False
            tot |= m
        # children splits: each child subtree defines a split (subtree vs rest) if
        # subtree is not a leaf and not the whole tree
        for m in masks:
            k = bin(m).count('1')
            if 1 < k < n - 1:
                splits_set.add(frozenset(i for i in range(n) if m >> i & 1))
        return tot, alltrivial
    post(tree)
    return splits_set

def rf(truth_path, est_path):
    tt = parse_newick(truth_path); et = parse_newick(est_path)
    tl = []; el = []
    leaves(tt, tl); leaves(et, el)
    if sorted(tl) != sorted(el):
        miss = set(tl) - set(el); extra = set(el) - set(tl)
        return None, f"taxa mismatch missing={len(miss)} extra={len(extra)}"
    n = len(tl)
    idx = {name: i for i, name in enumerate(tl)}
    st = splits(tt, idx); se = splits(et, idx)
    rf = len(st - se) + len(se - st)
    return rf / (2 * (n - 3)), f"rf={rf} splits_true={len(st)} splits_est={len(se)} n={n}"

if __name__ == '__main__':
    v, msg = rf(sys.argv[1], sys.argv[2])
    print(f"nrf={v if v is None else round(v,4)} {msg}")
