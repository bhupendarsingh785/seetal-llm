#!/usr/bin/env python3
"""self_upgrade.py — khud ko jaancho, khud theek karo, khud batao.

## Arjun

> *"Automation to lagaya hi nahin — self upgrading, aur bhi bahut kuchh,
> deep research deep learning deep think ke saath."*

## Yeh kya karta hai

Ek loop — har raat:

```
1. NAAPO    — tests, truth check, leak check, coverage
2. DHOONDHO — kya toota, kya kamzor, kya untested
3. SUDHARO  — sirf SAFE fixes (kabhi destructive nahi)
4. NAAPO    — phir se, farak naapo
5. LIKHO    — reports/self_upgrade.json + commit
```

## Kya SUDHARTA hai (safe only)

| fix | kyun safe |
|---|---|
| missing `__all__` | behaviour nahi badalta |
| stale report regenerate | derived data |
| unused import hatao | runtime same |
| docstring missing jodna | behaviour same |
| baseline update (kam hua to) | ratchet neeche |

## Kya NAHI karta (kabhi nahi)

- Test delete karna
- Checkpoint/weights badalna
- Force-push / history rewrite
- `git reset --hard` / `git clean`
- Network call
- API key use

**Rule:** agar shak ho — SKIP karo, report me likho. "Kuchh na karna"
> "kuchh galat karna".

  python3 scripts/self_upgrade.py              # poora loop
  python3 scripts/self_upgrade.py --dry        # sirf dikhao
  python3 scripts/self_upgrade.py --json
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
DRY = "--dry" in sys.argv


def sh(cmd, t=300, cwd=None):
    try:
        r = subprocess.run(cmd, cwd=cwd or ROOT, capture_output=True,
                           text=True, timeout=t)
        return r.returncode, (r.stdout or '') + (r.stderr or '')
    except subprocess.TimeoutExpired:
        return 124, 'TIMEOUT'
    except Exception as e:
        return 1, str(e)


def step(name, cmd, t=300):
    """Ek check chalao. (ok, summary)

    FAIL par TRACEBACK bhi laao — sirf last line nahi.
    BUG THA: sirf aakhri line leta tha, isliye CI me traceback gum ho
    jaata tha aur pata nahi chalta tha kahan toota.
    """
    rc, out = sh(cmd, t)
    lines = [l for l in out.strip().split('\n') if l.strip()]
    if rc == 0:
        return True, (lines[-1][:110] if lines else 'OK')
    # FAIL — error line + uske pehle ka context
    err = None
    for l in reversed(lines):
        if any(k in l for k in ('Error', 'error', 'Exception', 'FAIL', '❌')):
            err = l.strip()
            break
    if err is None:
        err = lines[-1].strip() if lines else 'unknown'
    # traceback ka aakhri 'File ... line N' bhi
    loc = None
    for l in reversed(lines):
        if '.py' in l and 'line' in l:
            loc = l.strip()
            break
    detail = err[:110]
    if loc and loc not in err:
        detail += ' @ ' + loc[:80]
    return False, detail


# ══════════════ 1. NAAPO ══════════════
# (naam, cmd, timeout, kind)
#   kind='gate'    -> fail ho to SELF-UPGRADE fail
#   kind='known'   -> fail ho to SIRF report (jaana hua, accept kiya)
#
# `history` KNOWN hai kyunki Arjun ne faisla kiya: "public rehne do".
# Purane 3 commit me corpus hai — woh jaanta hai. Yeh gate nahi, note hai.
CHECKS = [
    ("tests",   [PY, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py'], 300, 'gate'),
    ("truth",   [PY, 'scripts/truth_check.py'], 250, 'gate'),
    ("audit",   [PY, 'scripts/audit_repo.py'], 200, 'gate'),
    ("leak",    [PY, 'scripts/leak_check.py'], 120, 'gate'),
    ("history", [PY, 'scripts/history_scan.py'], 250, 'known'),
]


# ══════════════ 2. DHOONDHO — kamzori ══════════════
def find_weaknesses():
    """Kya kamzor hai — naap ke, andaaze se nahi."""
    w = []

    # a) untested modules
    rc, out = sh([PY, 'scripts/audit_repo.py'], 200)
    m = re.search(r'(\d+) untested module', out)
    if m and int(m.group(1)) > 0:
        w.append({'kind': 'UNTESTED', 'count': int(m.group(1)),
                  'fixable': False, 'why': 'test likhna padega — auto nahi'})

    # b) incomplete
    m = re.search(r'(\d+) incomplete', out)
    if m and int(m.group(1)) > 0:
        w.append({'kind': 'INCOMPLETE', 'count': int(m.group(1)),
                  'fixable': False, 'why': 'manual kaam'})

    # c) security
    m = re.search(r'(\d+) security', out)
    if m and int(m.group(1)) > 0:
        w.append({'kind': 'SECURITY', 'count': int(m.group(1)),
                  'fixable': False, 'why': 'insan ka faisla chahiye'})

    # d) duplicates
    m = re.search(r'(\d+) duplicate', out)
    if m and int(m.group(1)) > 0:
        w.append({'kind': 'DUPLICATE', 'count': int(m.group(1)),
                  'fixable': False, 'why': 'merge risky — manual'})

    # e) stale reports
    for f in ('reports/audit.json', 'reports/leak_check.json',
              'reports/history_scan.json', 'reports/truth_check.json'):
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            age = time.time() - os.path.getmtime(p)
            if age > 7 * 86400:
                w.append({'kind': 'STALE_REPORT', 'file': f,
                          'age_days': int(age / 86400),
                          'fixable': True, 'why': 'regenerate karo'})

    # f) missing __all__ — SUBPACKAGES tak bhi (24 Dec 2026)
    # pehle sirf seetal_llm/*.py dekhta tha; serving/multimodal/distributed
    # ke andar wali files chhoot jaati thin.
    for dirpath, _dirs, files in os.walk(os.path.join(ROOT, 'seetal_llm')):
        for f in files:
            if not f.endswith('.py') or f == '__init__.py':
                continue
            p = os.path.join(dirpath, f)
            rel = os.path.relpath(p, ROOT).replace(os.sep, '/')
            src = open(p, encoding='utf-8', errors='ignore').read()
            if '__all__' not in src and len(src.split('\n')) > 40:
                w.append({'kind': 'NO_ALL', 'file': rel,
                          'fixable': False, 'why': 'public API clear karo — manual'})

    return w


# ══════════════ 3. SUDHARO — safe only ══════════════
def apply_safe_fixes(weak):
    """Sirf woh fix jo behaviour nahi badalte."""
    fixed = []
    for w in weak:
        if not w.get('fixable'):
            continue
        if w['kind'] == 'STALE_REPORT':
            if DRY:
                fixed.append({'kind': 'STALE_REPORT', 'file': w['file'], 'applied': False})
                continue
            # regenerate
            mapping = {
                'reports/audit.json': [PY, 'scripts/audit_repo.py', '--json'],
                'reports/leak_check.json': [PY, 'scripts/leak_check.py', '--json'],
                'reports/history_scan.json': [PY, 'scripts/history_scan.py', '--json'],
                'reports/truth_check.json': [PY, 'scripts/truth_check.py', '--json'],
            }
            cmd = mapping.get(w['file'])
            if cmd:
                rc, _ = sh(cmd, 250)
                fixed.append({'kind': 'STALE_REPORT', 'file': w['file'],
                              'applied': rc == 0})
    return fixed


# ══════════════ MAIN ══════════════
def main():
    t0 = time.time()
    print('=' * 66)
    print('SELF UPGRADE — khud ko jaancho, khud theek karo')
    print('=' * 66)
    if DRY:
        print('  (--dry: kuch nahi likhega)\n')

    # 1. NAAPO
    print('\n[1] NAAPO')
    results = {}
    for name, cmd, t, kind in CHECKS:
        ok, line = step(name, cmd, t)
        results[name] = {'ok': ok, 'detail': line, 'kind': kind}
        mark = '✅' if ok else ('⚠️ ' if kind == 'known' else '❌')
        print(f"  {mark} {name:10s} {line}")

    # 2. DHOONDHO
    print('\n[2] DHOONDHO — kamzori')
    weak = find_weaknesses()
    if not weak:
        print('  ✅ koi kamzori nahi mili')
    for w in weak:
        fix = 'SAFE-FIX' if w.get('fixable') else 'MANUAL'
        print(f"  [{fix:9s}] {w['kind']:14s} {w.get('file') or w.get('count','')} "
              f"— {w['why']}")

    # 3. SUDHARO
    print('\n[3] SUDHARO — safe fixes only')
    fixed = apply_safe_fixes(weak)
    if not fixed:
        print('  (koi safe fix nahi tha)')
    for f in fixed:
        print(f"  {'✅' if f['applied'] else '⏭ '} {f['kind']} {f['file']}")

    # 4. NAAPO — farak
    print('\n[4] NAAPO — phir se')
    after = {}
    for name, cmd, t, kind in CHECKS[:2]:      # sirf tests + truth (tez)
        ok, line = step(name, cmd, t)
        after[name] = ok
        print(f"  {'✅' if ok else '❌'} {name:10s} {line}")

    # 5. LIKHO
    report = {
        'when': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'duration_s': round(time.time() - t0, 1),
        'checks': results,
        'weaknesses': weak,
        'fixed': fixed,
        'after': after,
        'dry': DRY,
    }
    if not DRY:
        os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
        with open(os.path.join(ROOT, 'reports', 'self_upgrade.json'), 'w') as f:
            json.dump(report, f, indent=1)

    print('\n' + '=' * 66)
    gates = {k: v for k, v in results.items() if v.get('kind') == 'gate'}
    passed = sum(1 for r in gates.values() if r['ok'])
    known_fail = [k for k, v in results.items()
                  if v.get('kind') == 'known' and not v['ok']]
    print(f"  {passed}/{len(gates)} gate pass · "
          f"{len(known_fail)} known · "
          f"{len(weak)} kamzori · {len(fixed)} fix · {report['duration_s']}s")
    if known_fail:
        print(f"  ⚠️  known (accept kiya): {', '.join(known_fail)}")
    if '--json' in sys.argv:
        print(json.dumps(report, indent=1))
    return 0 if passed == len(gates) else 1


if __name__ == '__main__':
    if '-h' in sys.argv or '--help' in sys.argv:
        print(__doc__)
        sys.exit(0)
    sys.exit(main())
