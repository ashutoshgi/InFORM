#!/usr/bin/env python3
"""List historical machine-specific paths prior to publication.

Core supported programs should be clean. Legacy research scripts are inventoried
separately, never modified automatically.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERN = re.compile('|'.join(['/scr'+'atch/', '/me'+'dia/', '/home/'+'ashutosh', 'tinker'+'cliffs', 'ashutosh'+'22']))
for label, roots in [
    ('SUPPORTED', [ROOT/'inform', ROOT/'scripts']),
    ('HISTORICAL ARCHIVE', [ROOT/'research_archive']),
]:
    print('\n'+label)
    found = 0
    for base in roots:
        for path in sorted(base.rglob('*')):
            if not path.is_file() or path.suffix not in {'.py','.slurm','.sh','.json','.yaml','.md'}:
                continue
            for lineno, line in enumerate(path.read_text(encoding='utf-8',errors='replace').splitlines(),1):
                if PATTERN.search(line):
                    found += 1
                    print(f'{path.relative_to(ROOT)}:{lineno}: {line[:160]}')
    print(f'Matches: {found}')
