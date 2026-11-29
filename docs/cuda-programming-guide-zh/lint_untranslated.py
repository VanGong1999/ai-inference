#!/usr/bin/env python3
"""List lines in the translated chunks that still contain untranslated English.

Two kinds of leftovers are reported:

  prose   a paragraph line that is byte-identical to the English source and
          reads like English prose (not code, not an identifier list)
  table   a table row that is byte-identical to the English source and has
          cells containing English words (identifiers and code are excluded
          by a heuristic on punctuation)

Both are reported with the source line number so the translation can be
patched in place without touching the surrounding structure.

Usage:  python3 lint_untranslated.py [chunk ...]
"""
import os
import re
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
CH = os.path.join(HERE, 'chunks')
EN = os.path.join(HERE, 'en', 'chunks')

WORD = re.compile(r'[A-Za-z]{3,}')
CJK = re.compile(r'[一-鿿]')

# A cell that is mostly identifiers / code, not natural-language text.
CODEY = re.compile(r'[(){};=<>*&[\]]|::|__|\d+[A-Za-z]')


def read(p):
    with open(p, encoding='utf-8') as f:
        return f.read()


def is_english_prose(s):
    """True if the line looks like English prose rather than code."""
    s = s.strip()
    if not s or s.startswith(('|', '!', '#', '-', '*', '$', '>', '`')):
        return False
    if CJK.search(s):
        return False
    if len(WORD.findall(s)) < 6:
        return False
    # code-ish lines have brackets/semicolons/pointers and few spaces
    if CODEY.search(s) and s.count(' ') < len(WORD.findall(s)):
        return False
    return True


def english_label_cells(row):
    """English words in a table row, ignoring cells that look like code."""
    out = []
    for cell in row.strip().strip('|').split('|'):
        cell = cell.strip()
        if not cell or CJK.search(cell):
            continue
        words = WORD.findall(cell)
        if len(words) < 2:
            continue
        if CODEY.search(cell):
            continue
        out.append(cell)
    return out


def main():
    names = sys.argv[1:]
    if not names:
        names = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(CH, 'c*.md')))
    total = 0
    for n in names:
        enp = os.path.join(EN, n + '.md')
        zhp = os.path.join(CH, n + '.md')
        if not (os.path.exists(enp) and os.path.exists(zhp)):
            continue
        en = read(enp).split('\n')
        zh = read(zhp).split('\n')
        # code fences are preserved 1:1, so the zh line index tells us
        # whether a given line is inside a code block
        in_code = [False] * len(zh)
        flag = False
        for i, l in enumerate(zh):
            if l.startswith('```'):
                flag = not flag
                continue
            in_code[i] = flag
        rows = []
        for i in range(min(len(en), len(zh))):
            e, z = en[i], zh[i]
            if e != z or CJK.search(e) or in_code[i]:
                continue
            if e.startswith('|'):
                cells = english_label_cells(e)
                if cells:
                    rows.append((i + 1, e, cells))
            elif is_english_prose(e):
                rows.append((i + 1, e, None))
        if rows:
            print(f'### {n}  ({len(rows)} lines)')
            for ln, text, cells in rows:
                print(f'  {ln}: {text[:400]}')
            total += len(rows)
    print(f'\nTOTAL {total}')


if __name__ == '__main__':
    main()
