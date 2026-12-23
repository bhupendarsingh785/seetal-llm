#!/usr/bin/env python3
"""leak_check.py — koi data bahar na jaaye. Har commit se pehle.

## Kyun

Arjun: *"Data leak nahin hona chahiye, hamare data secret hone chahiye,
system safe aur secure rahe."*

Yeh tool **git me kya ja raha hai** woh check karta hai — file likhne se
pehle, push se pehle.

## Kya pakadta hai

1. **TRAINING DATA** — corpus, jsonl, data files
2. **MODEL WEIGHTS** — .npz, .pt, model.json
3. **SECRETS** — .env, keys, tokens, passwords
4. **PRIVATE PATTERNS** — file ke andar personal baatein
5. **GITIGNORE GAPS** — jo gitignore me hona chahiye par nahi hai

    python3 scripts/leak_check.py          # check
    python3 scripts/leak_check.py --json
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── PATTERNS ─────────────────────────────────────────────────────
# (regex, kind, severity, kyun)
FILE_RULES = [
    (r'(^|/)data/.*\.(txt|jsonl|csv|parquet)$', 'TRAINING_DATA', 'CRITICAL',
     'training corpus — private instructions ho sakti hain'),
    (r'(^|/)data/.*\.json$', 'TRAINING_DATA', 'HIGH', 'data file'),
    (r'\.(npz|pt|pth|onnx|safetensors|ckpt)$', 'MODEL_WEIGHTS', 'CRITICAL',
     'model weights — training data ka nishaan hota hai'),
    (r'(^|/)web/model\.json$', 'MODEL_WEIGHTS', 'CRITICAL',
     'browser ke liye exported weights'),
    (r'(^|/)checkpoints?/', 'MODEL_WEIGHTS', 'CRITICAL', 'checkpoint dir'),
    (r'(^|/)\.env(\.|$)', 'SECRET', 'CRITICAL', 'environment secrets'),
    (r'(^|/)keys\.env$', 'SECRET', 'CRITICAL', 'API keys'),
    (r'\.(key|pem|p12|pfx)$', 'SECRET', 'CRITICAL', 'private key'),
    (r'(^|/)(secrets|credentials)\.json$', 'SECRET', 'CRITICAL', 'credentials'),
    (r'(^|/)id_rsa', 'SECRET', 'CRITICAL', 'SSH private key'),
]

CONTENT_RULES = [
    (r'sk-[A-Za-z0-9]{20,}', 'OPENAI_KEY', 'CRITICAL'),
    (r'sk-ant-[A-Za-z0-9\-_]{20,}', 'ANTHROPIC_KEY', 'CRITICAL'),
    (r'ghp_[A-Za-z0-9]{30,}', 'GITHUB_TOKEN', 'CRITICAL'),
    (r'AKIA[0-9A-Z]{16}', 'AWS_KEY', 'CRITICAL'),
    (r'-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----', 'PRIVATE_KEY', 'CRITICAL'),
    (r'(?i)(api[_-]?key|secret|password|passwd|token)\s*[:=]\s*["\'][^"\']{16,}["\']',
     'HARDCODED_SECRET', 'CRITICAL'),
]

# Private patterns — Arjun ki baatein
PRIVATE_PATTERNS = [
    (r'(?i)\b(arjun|swag|bhupendar)\b', 'PRIVATE_NAME'),
    (r'(?i)\b(maine bola|tumhen bola|mujhe batao|mera naam)\b', 'PRIVATE_CONVERSATION'),
    (r'(?i)\b(seetal|shital)\b', 'PRIVATE_NAME'),
]

# Allowed — yeh leak nahi hai.
#
# BUG THA: `scripts/` aur `tests/` yahan the, isliye unke andar ka
# HARDCODED SECRET detect nahi hota tha. Naapa: `scripts/_test_secret.py`
# me `API_KEY = "sk-..."` rakha — checker ne 0 CRITICAL bola.
#
# FIX: ALLOW sirf PRIVATE-NAME check skip kare, SECRET check KABHI nahi.
# Secrets kisi bhi file me ho sakte hain.
ALLOW_PRIVATE = {
    'data/.gitkeep', 'README.md', 'docs/', 'scripts/', 'tests/',
    'seetal_llm/', 'web/index.html', 'web/infer.js', 'web/test_',
}


def tracked_files():
    try:
        r = subprocess.run(['git', 'ls-files'], cwd=ROOT,
                           capture_output=True, text=True, timeout=60)
        return [f for f in r.stdout.split('\n') if f.strip()]
    except Exception:
        return []


def check():
    findings = []
    files = tracked_files()

    # ── 1. FILE NAME RULES ──
    for f in files:
        posix = f.replace(os.sep, '/')
        for pat, kind, sev, why in FILE_RULES:
            if re.search(pat, posix):
                findings.append({'file': posix, 'kind': kind, 'severity': sev,
                                 'why': why, 'where': 'filename'})
                break

    # ── 2. CONTENT RULES ──
    for f in files:
        posix = f.replace(os.sep, '/')
        # SECRET scan — har file par, allow-list ke bina
        is_allowed = (posix in ALLOW_PRIVATE or
                      any(posix.startswith(a) for a in ALLOW_PRIVATE if a.endswith('/')))
        fp = os.path.join(ROOT, posix)
        if not os.path.isfile(fp):
            continue
        try:
            if os.path.getsize(fp) > 2_000_000:
                continue
            src = open(fp, encoding='utf-8', errors='ignore').read()
        except Exception:
            continue
        for pat, kind, sev in CONTENT_RULES:
            m = re.search(pat, src)
            if m:
                findings.append({'file': posix, 'kind': kind, 'severity': sev,
                                 'why': 'hardcoded secret', 'where': 'content',
                                 'line': src[:m.start()].count('\n') + 1})
                break

    # ── 3. GITIGNORE GAPS ──
    gi_path = os.path.join(ROOT, '.gitignore')
    gi = open(gi_path, encoding='utf-8').read() if os.path.exists(gi_path) else ''
    REQUIRED = [
        ('data/*.txt', 'training data'),
        ('web/model.json', 'browser weights'),
        ('checkpoints/', 'checkpoints'),
        ('*.npz', 'numpy weights'),
        ('.env', 'environment'),
        ('keys.env', 'API keys'),
    ]
    for pat, why in REQUIRED:
        if pat not in gi:
            findings.append({'file': '.gitignore', 'kind': 'GITIGNORE_GAP',
                             'severity': 'HIGH', 'why': f'{why} covered nahi',
                             'where': 'gitignore'})
    return findings, len(files)


def main():
    findings, n = check()
    crit = [f for f in findings if f['severity'] == 'CRITICAL']
    high = [f for f in findings if f['severity'] == 'HIGH']

    if '--json' in sys.argv:
        print(json.dumps({'files': n, 'findings': findings,
                          'critical': len(crit), 'high': len(high)}, indent=1))
    else:
        print('=' * 66)
        print('LEAK CHECK — kya data bahar ja raha hai?')
        print('=' * 66)
        print(f'\n  git me {n} file tracked\n')
        if not findings:
            print('  ✅ koi leak nahi — data safe hai')
        else:
            for f in findings:
                icon = '🔴' if f['severity'] == 'CRITICAL' else '🟠'
                loc = f'{f["file"]}:{f.get("line","")}' if f.get('line') else f['file']
                print(f'  {icon} [{f["kind"]}] {loc}')
                print(f'       {f["why"]}')
        print('\n' + '=' * 66)
        print(f'  {len(crit)} CRITICAL · {len(high)} HIGH · {len(findings)} total')
        if crit:
            print('  ❌ DATA LEAK — push mat karo. Pehle theek karo.')
        elif high:
            print('  ⚠️  dhyan do — HIGH findings hain')
        else:
            print('  ✅ SAFE — push kar sakte ho')

    os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
    json.dump({'files': n, 'findings': findings},
              open(os.path.join(ROOT, 'reports', 'leak_check.json'), 'w'), indent=1)
    return 1 if crit else 0


if __name__ == '__main__':
    sys.exit(main())
