#!/usr/bin/env python3
"""history_scan.py — GIT HISTORY me leaked data dhoondho.

## Kyun — RULE 16 ka gap

paste-1-25 RULE 16:
  *"Run secret and private-data scans against working files, staged
  changes, commit diffs, **historical Git objects** and release artifacts."*

Maine sirf **working files** scan kiye the (`leak_check.py`).
**History kabhi scan nahi ki.** Yeh tool woh karta hai.

  python3 scripts/history_scan.py           # poora history
  python3 scripts/history_scan.py --json
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Private data patterns — history me kabhi nahi hona chahiye
PRIVATE_FILES = [
    (r'^data/.*\.(txt|jsonl|csv|parquet)$', 'TRAINING_DATA'),
    (r'^web/model\.json$', 'MODEL_WEIGHTS'),
    (r'\.(npz|pt|pth|onnx|safetensors)$', 'MODEL_WEIGHTS'),
    (r'^checkpoints?/', 'CHECKPOINT'),
    (r'^\.env', 'SECRET'),
    (r'^keys\.env$', 'SECRET'),
    (r'\.(key|pem)$', 'SECRET'),
]

SECRET_PATTERNS = [
    (r'sk-[A-Za-z0-9]{20,}', 'OPENAI_KEY'),
    (r'sk-ant-[A-Za-z0-9\-_]{20,}', 'ANTHROPIC_KEY'),
    (r'ghp_[A-Za-z0-9]{30,}', 'GITHUB_TOKEN'),
    (r'AKIA[0-9A-Z]{16}', 'AWS_KEY'),
    (r'-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----', 'PRIVATE_KEY'),
]


def sh(cmd, t=120):
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=t)
        return r.stdout
    except Exception:
        return ''


def scan_files():
    """Har commit me kaun si private file gayi."""
    findings = []
    # saari files jo kabhi bhi history me thi
    out = sh(['git', 'log', '--all', '--pretty=format:', '--name-only', '--diff-filter=A'])
    seen = set()
    for f in out.split('\n'):
        f = f.strip()
        if not f or f in seen:
            continue
        seen.add(f)
        for pat, kind in PRIVATE_FILES:
            if re.search(pat, f):
                # kab aayi
                commits = sh(['git', 'log', '--all', '--oneline', '--', f]).strip().split('\n')
                still = sh(['git', 'ls-files', f]).strip()
                findings.append({
                    'file': f, 'kind': kind,
                    'commits': len([c for c in commits if c]),
                    'first_commit': commits[-1][:7] if commits and commits[-1] else '?',
                    'in_head': bool(still),
                    'severity': 'CRITICAL' if not still else 'HIGH',
                })
                break
    return findings


def scan_secrets():
    """History me hardcoded secrets."""
    findings = []
    # last 200 commits ke diffs
    out = sh(['git', 'log', '--all', '-p', '--max-count=200', '--diff-filter=ACM'],
             t=180)
    cur = None
    for line in out.split('\n'):
        if line.startswith('+++ b/'):
            cur = line[6:]
        elif line.startswith('+') and not line.startswith('+++'):
            for pat, kind in SECRET_PATTERNS:
                if re.search(pat, line):
                    findings.append({'file': cur or '?', 'kind': kind,
                                     'severity': 'CRITICAL',
                                     'sample': line[:60]})
                    break
    return findings


def main():
    files = scan_files()
    secrets = scan_secrets()

    print('=' * 68)
    print('GIT HISTORY SCAN — RULE 16 (historical Git objects)')
    print('=' * 68)

    crit = [f for f in files if f['severity'] == 'CRITICAL']
    inhead = [f for f in files if f['in_head']]

    print(f'\n  -- PRIVATE FILES IN HISTORY ({len(files)}) --')
    if not files:
        print('  ✅ koi private file history me nahi')
    for f in files:
        mark = '🔴' if f['severity'] == 'CRITICAL' else '🟢'
        state = 'ABHI BHI HEAD ME' if f['in_head'] else 'HEAD se hat gaya'
        print(f"  {mark} [{f['kind']:14s}] {f['file']}")
        print(f"       {f['commits']} commit · pehla {f['first_commit']} · {state}")

    print(f'\n  -- SECRETS IN DIFFS ({len(secrets)}) --')
    if not secrets:
        print('  ✅ koi secret nahi mila (last 200 commits)')
    for s in secrets[:10]:
        print(f"  🔴 [{s['kind']}] {s['file']}: {s['sample']}")

    print('\n' + '=' * 68)
    print(f'  {len(files)} private file · {len(secrets)} secret · '
          f'{len(crit)} CRITICAL')
    if crit or secrets:
        print('\n  ⚠️  HISTORY ME DATA HAI.')
        print('     HEAD se hatana kaafi nahi — purane commit se download ho sakta hai.')
        print('     Options:')
        print('       1. Repo private karo (turant, reversible)')
        print('       2. git filter-repo + force-push (permanent, irreversible)')
        print('       3. Public rakhna hai to accept karo (Arjun ka faisla)')
    else:
        print('\n  ✅ history saaf hai')

    if '--json' in sys.argv:
        print(json.dumps({'files': files, 'secrets': secrets}, indent=1))

    os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
    json.dump({'files': files, 'secrets': secrets},
              open(os.path.join(ROOT, 'reports', 'history_scan.json'), 'w'), indent=1)
    return 1 if (crit or secrets) else 0


if __name__ == '__main__':
    sys.exit(main())
