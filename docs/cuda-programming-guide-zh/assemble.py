#!/usr/bin/env python3
"""Assemble translated chunks into the final per-chapter markdown files.

Reads  chunks/cNNN.md  (Chinese, translated per chunk)
Writes the chapter files in this directory.

Usage:  python3 assemble.py
"""
import os, re, sys, glob

HERE = os.path.dirname(os.path.abspath(__file__))
CH = os.path.join(HERE, 'chunks')
EN = os.path.join(HERE, 'en', 'chunks')

# chapter -> (output filename, title, [chunk names])
CHAPTERS = [
    ('00-前言与导读.md',  '前言与导读',      ['c000']),
    ('01-引言.md',        '第 1 章　引言',   ['c001']),
    ('02-在-CUDA-中编程-GPU.md', '第 2 章　在 CUDA 中编程 GPU',
     ['c002', 'c003', 'c004', 'c005', 'c006', 'c007']),
    ('03-高级-CUDA.md',   '第 3 章　高级 CUDA',
     ['c008', 'c009', 'c010', 'c011']),
    ('04-CUDA-特性.md',   '第 4 章　CUDA 特性',
     ['c012', 'c013', 'c014', 'c015', 'c016', 'c017', 'c018', 'c019', 'c020',
      'c021', 'c022', 'c023', 'c024', 'c025', 'c026', 'c027', 'c028', 'c029',
      'c030', 'c031']),
    ('05-技术附录.md',    '第 5 章　技术附录',
     ['c032', 'c033', 'c034', 'c035', 'c036', 'c037', 'c038', 'c039', 'c040',
      'c041', 'c042', 'c043']),
    ('06-声明.md',        '第 6 章　声明',   ['c044']),
]


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return f.read()


def main():
    missing = []
    for fname, title, chunks in CHAPTERS:
        parts = []
        for c in chunks:
            t = read(os.path.join(CH, c + '.md'))
            if t is None:
                missing.append(c)
                continue
            parts.append(t.rstrip() + '\n')
        if not parts:
            print(f'SKIP {fname}: no chunks translated yet')
            continue
        body = '\n'.join(parts)
        # The preface starts at heading level 2 in the source; give every
        # chapter file a level-1 title so the files are self-contained.
        if not body.lstrip('\n').startswith('# '):
            body = f'# {title}\n\n' + body.lstrip('\n')
        with open(os.path.join(HERE, fname), 'w', encoding='utf-8') as f:
            f.write(body)
        print(f'WROTE {fname}  ({len(body)} chars)')
    if missing:
        print(f'\nMISSING CHUNKS ({len(missing)}): {" ".join(missing)}')
        return 1
    print('\nAll chunks assembled.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
