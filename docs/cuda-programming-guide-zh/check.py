#!/usr/bin/env python3
"""Verify translated chunks against the English source.

Checks, per chunk:
  * every code fence in EN has a matching one in ZH
  * every image reference in EN appears in ZH
  * every table row (| ... |) in EN has a counterpart in ZH
  * every footnote reference [^x] in EN appears in ZH
  * heading count matches
  * ZH has no leftover long runs of untranslated English prose

Usage:  python3 check.py [chunk ...]     (default: all)
"""
import os, re, sys, glob

HERE = os.path.dirname(os.path.abspath(__file__))
CH = os.path.join(HERE, 'chunks')
EN = os.path.join(HERE, 'en', 'chunks')

CODE_RE = re.compile(r'^```', re.M)
IMG_RE = re.compile(r'!\[Figure (\d+)\]\(([^)]+)\)')
FN_RE = re.compile(r'\[\^([\w.-]+)\]')
HEAD_RE = re.compile(r'^(#{1,6}) ', re.M)
ROW_RE = re.compile(r'^\|.*\|\s*$', re.M)
ITEM_RE = re.compile(r'^- ', re.M)


def fences(t):
    return len(CODE_RE.findall(t))


def check(name):
    en = read(os.path.join(EN, name + '.md'))
    zh = read(os.path.join(CH, name + '.md'))
    if zh is None:
        return name, 'MISSING', []
    problems = []

    if fences(en) != fences(zh):
        problems.append(f'code fences: en={fences(en)} zh={fences(zh)}')

    en_imgs = IMG_RE.findall(en)
    zh_imgs = IMG_RE.findall(zh)
    if len(en_imgs) != len(zh_imgs):
        problems.append(f'images: en={len(en_imgs)} zh={len(zh_imgs)}')
    else:
        for (n1, p1), (n2, p2) in zip(en_imgs, zh_imgs):
            if n1 != n2 or p1 != p2:
                problems.append(f'image mismatch: {n1}/{p1} vs {n2}/{p2}')
                break

    en_fns = set(FN_RE.findall(en))
    zh_fns = set(FN_RE.findall(zh))
    missing_fn = en_fns - zh_fns
    if missing_fn:
        problems.append(f'missing footnote refs: {sorted(missing_fn)[:5]}')

    en_heads = len(HEAD_RE.findall(en))
    zh_heads = len(HEAD_RE.findall(zh))
    if en_heads != zh_heads:
        problems.append(f'headings: en={en_heads} zh={zh_heads}')

    en_rows = len(ROW_RE.findall(en))
    zh_rows = len(ROW_RE.findall(zh))
    if en_rows != zh_rows:
        problems.append(f'table rows: en={en_rows} zh={zh_rows}')

    en_items = len(ITEM_RE.findall(en))
    zh_items = len(ITEM_RE.findall(zh))
    if en_items != zh_items:
        problems.append(f'list items: en={en_items} zh={zh_items}')

    # untranslated prose detection: long lines with no CJK characters
    # (ignore code blocks, tables, image lines)
    in_code = False
    untranslated = 0
    zh_lines = zh.split('\n')
    for i, line in enumerate(zh_lines):
        if line.startswith('```'):
            in_code = not in_code
            continue
        if in_code or line.startswith('|') or line.startswith('!['):
            continue
        # A code line that the PDF put between two fences (the fence was closed
        # mid-signature) is still code and must not be translated.
        if fenced_around(zh_lines, i):
            continue
        s = line.strip()
        if len(s) > 120 and not re.search(r'[一-鿿]', s):
            untranslated += 1
    if untranslated:
        problems.append(f'{untranslated} long lines with no Chinese')

    return name, ('OK' if not problems else 'WARN'), problems


def read(p):
    with open(p, encoding='utf-8') as f:
        return f.read()


def fenced_around(lines, i):
    """True if line i sits between a closing and an opening code fence.

    The PDF sometimes breaks a code block in the middle of a signature, so the
    extracted markdown has the continuation as a plain line sandwiched between
    two fences.  Such a line is code and must stay untranslated.
    """
    j = i - 1
    while j >= 0 and not lines[j].strip():
        j -= 1
    if j < 0 or not lines[j].startswith('```'):
        return False
    k = i + 1
    while k < len(lines) and not lines[k].strip():
        k += 1
    return k < len(lines) and lines[k].startswith('```')


def main():
    names = sys.argv[1:]
    if not names:
        names = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(CH, 'c*.md')))
    bad = 0
    for n in names:
        name, status, problems = check(n)
        if status != 'OK':
            bad += 1
            print(f'{name}: {status}')
            for p in problems:
                print(f'    - {p}')
        else:
            print(f'{name}: OK')
    print(f'\n{len(names) - bad}/{len(names)} chunks OK')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
