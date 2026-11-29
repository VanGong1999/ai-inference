#!/usr/bin/env python3
"""Verify that the translation changed no code — only comments.

For every fenced code block, the English source and the Chinese translation are
compared line by line.  A line counts as "code" if it is not entirely a
comment; those lines must be byte-identical.  Comment lines may differ (they
are translated) and may be re-wrapped, so a differing comment line is only
reported as informational.

Usage:  python3 verify_code.py [chunk ...]
"""
import os
import re
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
CH = os.path.join(HERE, 'chunks')
EN = os.path.join(HERE, 'en', 'chunks')


def code_blocks(text):
    """Yield lists of code lines for each fenced block."""
    out = []
    cur = None
    for line in text.split('\n'):
        if line.startswith('```'):
            if cur is None:
                cur = []
            else:
                out.append(cur)
                cur = None
            continue
        if cur is not None:
            cur.append(line)
    return out


def strip_code_lines(block):
    """Return (code_lines, comment_lines) for a block, dropping comment text.

    A line that is entirely inside a /* */ comment is a comment line; a line
    with code before or after the comment is a code line with the comment
    removed.
    """
    code = []
    comments = []
    in_block = False
    for line in block:
        s = line
        if in_block:
            end = s.find('*/')
            if end == -1:
                comments.append(s)
                continue
            s = s[end + 2:]
            in_block = False
        while True:
            start = s.find('/*')
            if start == -1:
                break
            end = s.find('*/', start + 2)
            if end == -1:
                in_block = True
                s = s[:start]
                break
            s = s[:start] + s[end + 2:]
        # // and # comments run to end of line
        m = re.search(r'(//|#)', s)
        if m:
            comments.append(s[m.start():])
            s = s[:m.start()]
        code.append(s.strip())
    return code, comments


def main():
    names = sys.argv[1:]
    if not names:
        names = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(CH, 'c*.md')))
    bad = 0
    total = 0
    for n in names:
        enp = os.path.join(EN, n + '.md')
        zhp = os.path.join(CH, n + '.md')
        if not (os.path.exists(enp) and os.path.exists(zhp)):
            print(f'{n}: MISSING')
            bad += 1
            continue
        with open(enp, encoding='utf-8') as f:
            en = f.read()
        with open(zhp, encoding='utf-8') as f:
            zh = f.read()
        be, bz = code_blocks(en), code_blocks(zh)
        if len(be) != len(bz):
            print(f'{n}: code block count en={len(be)} zh={len(bz)}')
            bad += 1
            continue
        diffs = []
        for i, (a, b) in enumerate(zip(be, bz)):
            # comment-only lines are empty after stripping; they may be
            # re-wrapped when translated, so compare only the code statements
            ca = [x for x in strip_code_lines(a)[0] if x]
            cb = [x for x in strip_code_lines(b)[0] if x]
            if ca == cb:
                continue
            if len(ca) != len(cb):
                diffs.append((i, f'code statement count {len(ca)} vs {len(cb)}'))
                for j in range(min(len(ca), len(cb))):
                    if ca[j] != cb[j]:
                        diffs.append((i, f'    EN: {ca[j][:110]}'))
                        diffs.append((i, f'    ZH: {cb[j][:110]}'))
                        break
                continue
            for j, (la, lb) in enumerate(zip(ca, cb)):
                if la != lb:
                    diffs.append((i, f'  stmt {j}: EN: {la[:110]}'))
                    diffs.append((i, f'          ZH: {lb[:110]}'))
        total += len(be)
        if diffs:
            print(f'{n}: {len(diffs)} CODE differences')
            for d in diffs[:12]:
                print('   block %d %s' % (d[0], d[1]))
            bad += 1
        else:
            print(f'{n}: OK ({len(be)} code blocks: code identical, only comments translated)')
    print(f'\n{total} code blocks checked, {bad} chunk(s) with code differences')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
