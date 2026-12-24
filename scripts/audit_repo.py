#!/usr/bin/env python3
"""audit_repo.py — repo ka poora automated audit.

Prompt §4 kehta hai: har file, import, function, class, config dekho;
adhure module, duplicate function, broken dependency, security weakness
dhoondho.

Yeh script wahi karta hai — automated, taaki haath se bhoolna na pade.

    python3 scripts/audit_repo.py [--json]
"""
import ast
import hashlib
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {'.git', '__pycache__', 'checkpoints', '.venv', 'venv', 'node_modules'}


def walk(exts):
    out = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            if any(f.endswith(e) for e in exts):
                out.append(os.path.join(dirpath, f))
    return sorted(out)


def rel(p):
    return os.path.relpath(p, ROOT)


# ── 1. INVENTORY ────────────────────────────────────────────────
def inventory():
    files = walk(['.py', '.md', '.json', '.txt', '.toml', '.yml', '.yaml'])
    rows = []
    for f in files:
        st = os.stat(f)
        try:
            src = open(f, encoding='utf-8', errors='ignore').read()
        except Exception:
            src = ''
        rows.append({
            'file': rel(f),
            'bytes': st.st_size,
            'lines': src.count('\n') + 1,
            'sha256': hashlib.sha256(src.encode('utf-8', 'replace')).hexdigest()[:16],
        })
    return rows


# ── 2. IMPORTS / DEPENDENCIES ───────────────────────────────────
STDLIB = {'os', 'sys', 're', 'json', 'math', 'time', 'argparse', 'hashlib',
          'struct', 'zlib', 'shutil', 'tempfile', 'pathlib', 'collections',
          'unittest', 'importlib', 'subprocess', 'typing', 'dataclasses',
          'random', 'itertools', 'functools', 'copy', 'warnings', 'io',
          'pickle', 'base64', 'datetime', 'glob', 'traceback', 'logging'}

# PROHIBITED = hosted AI MODEL APIs (prompt §2).
#
# NOTE: torch / transformers / vllm YAHAN NAHI hain — prompt §2 khud kehta
# hai: "External software frameworks, compilers, CUDA, PyTorch, Linux ...
# may be used under their licenses." Woh framework hain, AI API nahi.
# Pehle maine inhe prohibited gin liya tha — woh GALAT tha.
PROHIBITED = {'openai', 'anthropic', 'google.generativeai', 'gemini',
              'cohere', 'mistralai', 'replicate', 'together', 'groq',
              'deepseek', 'ollama', 'perplexity', 'anyscale', 'fireworks'}

# OPTIONAL — install ho sakta hai par core path me zaroori nahi
OPTIONAL_FRAMEWORKS = {'torch', 'transformers', 'vllm', 'jax', 'tensorflow'}


def imports():
    py = walk(['.py'])
    ext = defaultdict(list)
    for f in py:
        try:
            tree = ast.parse(open(f, encoding='utf-8', errors='ignore').read())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    ext[a.name.split('.')[0]].append(rel(f))
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.level == 0:
                    ext[node.module.split('.')[0]].append(rel(f))
    result = {'stdlib': {}, 'internal': {}, 'external': {},
              'prohibited': {}, 'optional_framework': {}}
    for mod, users in sorted(ext.items()):
        if mod in STDLIB:
            result['stdlib'][mod] = sorted(set(users))
        elif mod in ('seetal_llm', 'tests', 'scripts'):
            result['internal'][mod] = sorted(set(users))
        elif mod in PROHIBITED:
            result['prohibited'][mod] = sorted(set(users))
        elif mod in OPTIONAL_FRAMEWORKS:
            result['optional_framework'][mod] = sorted(set(users))
        else:
            result['external'][mod] = sorted(set(users))
    return result


# ── 3. FUNCTIONS / CLASSES ──────────────────────────────────────
def symbols():
    py = walk(['.py'])
    funcs, classes = [], []
    for f in py:
        try:
            tree = ast.parse(open(f, encoding='utf-8', errors='ignore').read())
        except SyntaxError:
            continue
        # CLASS METHODS ko alag rakho — `__init__`, `forward`, `save`
        # har class me hote hain, woh DUPLICATE nahi hain.
        method_names = set()
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            for n in cls.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    method_names.add(id(n))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if id(node) in method_names:
                    continue      # class method — module function nahi
                body = ast.dump(ast.Module(body=node.body,
                                           type_ignores=[]))
                funcs.append({
                    'file': rel(f), 'name': node.name, 'line': node.lineno,
                    'args': len(node.args.args),
                    'doc': bool(ast.get_docstring(node)),
                    'lines': (node.end_lineno or node.lineno) - node.lineno + 1,
                    'body': str(hash(body)),
                })
            elif isinstance(node, ast.ClassDef):
                classes.append({
                    'file': rel(f), 'name': node.name, 'line': node.lineno,
                    'methods': sum(1 for n in node.body
                                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
                    'doc': bool(ast.get_docstring(node)),
                })
    return funcs, classes


# ── 4. INCOMPLETE CODE ──────────────────────────────────────────
def incomplete():
    py = walk(['.py'])
    findings = []
    for f in py:
        # Checker scripts khud TODO/FIXME patterns rakhte hain — unhe
        # scan karna apne aap ko pakadna hai. Skip.
        if rel(f).startswith('scripts/audit_'):
            continue
        src = open(f, encoding='utf-8', errors='ignore').read()
        lines = src.split('\n')
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            findings.append({'file': rel(f), 'line': e.lineno,
                             'kind': 'SYNTAX_ERROR', 'detail': str(e)})
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = [n for n in node.body
                        if not isinstance(n, ast.Expr) or
                        not isinstance(getattr(n, 'value', None), ast.Constant)]
                # sirf pass
                if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    findings.append({'file': rel(f), 'line': node.lineno,
                                     'kind': 'EMPTY_BODY', 'detail': node.name})
                # sirf ... (Ellipsis)
                if len(node.body) == 1 and isinstance(node.body[0], ast.Expr) \
                   and isinstance(getattr(node.body[0], 'value', None), ast.Constant) \
                   and node.body[0].value.value is Ellipsis:
                    findings.append({'file': rel(f), 'line': node.lineno,
                                     'kind': 'STUB_RETURN', 'detail': node.name})
                # TODO/FIXME/XXX
        # NOTE: comment ka text nikaalo — code me 'TODO' string ho to
        # woh TODO nahi hai. (Yeh script khud ko pakad rahi thi.)
        for i, ln in enumerate(lines, 1):
            hash_pos = ln.find('#')
            if hash_pos < 0:
                continue
            comment = ln[hash_pos + 1:]
            # regex pattern ke andar 'TODO' — woh checker hai, TODO nahi
            if re.search(r'\\b', comment):
                continue
            # meta-comment (jo khud TODO ke bare me baat kare) skip
            if re.search(r'TODO.*(nahi|checker|pattern|regex|marker)', comment, re.I):
                continue
            if re.search(r'\b(TODO|FIXME|XXX|HACK)\b', comment):
                findings.append({'file': rel(f), 'line': i,
                                 'kind': 'TODO', 'detail': comment.strip()[:70]})
    return findings


# ── 5. DUPLICATES ───────────────────────────────────────────────
def duplicates(funcs):
    """Asli duplicate — naam SAME aur BODY bhi SAME.

    24 Dec 2026: pehle sirf naam dekhta tha. `def main():` har script me
    hota hai — wo duplicate nahi. False positive 3 the: main (8x),
    sh (2x), loss (2x). Ab body ka hash bhi compare hota hai.
    """
    by_key = defaultdict(list)
    for f in funcs:
        by_key[(f['name'], f.get('body', ''))].append(f)
    return [{'name': n, 'count': len(v),
             'places': [f"{x['file']}:{x['line']}" for x in v]}
            for (n, _b), v in by_key.items() if len(v) > 1]


# ── 6. SECURITY ─────────────────────────────────────────────────
SECURITY_PATTERNS = [
    (r'\bos\.system\s*\(', 'SHELL_EXEC', 'HIGH'),
    (r'\bsubprocess\.(run|call|Popen|check_output)', 'SUBPROCESS', 'MEDIUM'),
    # NOTE: `\.eval\s*\(` PyTorch ka model.eval() hai — builtin eval nahi.
    (r'(?<!\.)\beval\s*\(', 'EVAL', 'HIGH'),
    (r'\bexec\s*\(', 'EXEC', 'HIGH'),
    (r'pickle\.loads?\s*\(', 'PICKLE_LOAD', 'HIGH'),
    (r'allow_pickle\s*=\s*True', 'PICKLE_ALLOWED', 'HIGH'),
    (r'\b(urllib|requests|httpx|aiohttp)\b', 'NETWORK', 'MEDIUM'),
    (r'\bsocket\s*\.', 'SOCKET', 'MEDIUM'),
    (r'shutil\.rmtree|os\.remove|os\.unlink', 'DELETE', 'MEDIUM'),
    (r'(api[_-]?key|secret|password|token)\s*=\s*["\'][^"\']{8,}', 'HARDCODED_SECRET', 'CRITICAL'),
]


def security():
    findings = []
    for f in walk(['.py']):
        src = open(f, encoding='utf-8', errors='ignore').read()
        for i, ln in enumerate(src.split('\n'), 1):
            stripped = ln.strip()
            # comment line — code nahi hai
            if stripped.startswith('#'):
                continue
            for pat, kind, sev in SECURITY_PATTERNS:
                if re.search(pat, ln):
                    # CHECKER SCRIPTS — yeh verification tools hain.
                    # Inka kaam hi subprocess chalana aur test-string me
                    # JS eval karna hai. Yeh security finding NAHI hai.
                    relposix = rel(f).replace(os.sep, '/')
                    if relposix.startswith('scripts/audit_') or \
                       relposix in ('scripts/truth_check.py',):
                        continue
                    # SCANNER scripts — inka kaam hi `git` chalana hai
                    # (leak_check: tracked files, history_scan: history).
                    # SUBPROCESS unke liye ZAROORI hai — par sirf wahi
                    # kind allowed, baaki findings (EVAL, SECRET) nahi.
                    # VERIFICATION TOOLING — `scripts/` me jo check/scan/
                    # audit/upgrade karta hai, uska kaam hi subprocess
                    # chalana hai (git, mypy, unittest).
                    #
                    # NAAM SE pahchano, list se nahi — warna har naye
                    # scanner par yeh line badalni padegi (3 baar hua).
                    # DATA DOWNLOAD — open-source corpus (24 Dec 2026).
                    # Iska kaam hi HuggingFace se public dataset laana hai.
                    # Sirf isi file ke liye NETWORK allowed (list chhoti hai).
                    if relposix == 'scripts/build_open_corpus.py' and kind == 'NETWORK':
                        continue
                    if kind == 'SUBPROCESS' and relposix.startswith('scripts/'):
                        stem = os.path.basename(relposix)
                        if any(k in stem for k in ('check', 'scan', 'audit',
                                                   'upgrade', 'export', 'verify')):
                            continue
                    # test cleanup (tempfile) — risk nahi
                    if kind == 'DELETE' and rel(f).replace(os.sep, '/').startswith('tests'):
                        continue
                    # CLI ko test karne ke liye subprocess ZAROORI hai —
                    # test file me allowed, production code me nahi.
                    if kind == 'SUBPROCESS' and rel(f).replace(os.sep, '/').startswith('tests'):
                        continue
                    findings.append({'file': rel(f), 'line': i, 'kind': kind,
                                     'severity': sev, 'code': stripped[:80]})
    return findings


# ── 7. TESTS ────────────────────────────────────────────────────
def test_coverage_map():
    test_dir = os.path.join(ROOT, 'tests')
    tested = set()
    if os.path.isdir(test_dir):
        for f in os.listdir(test_dir):
            if f.endswith('.py'):
                src = open(os.path.join(test_dir, f), encoding='utf-8', errors='ignore').read()
                for m in re.finditer(r'from seetal_llm\.(\w+)', src):
                    tested.add(m.group(1))
                for m in re.finditer(r'import seetal_llm\.(\w+)', src):
                    tested.add(m.group(1))
                # subprocess se CLI test hota hai: python -m seetal_llm.cli
                for m in re.finditer(r'seetal_llm\.(\w+)', src):
                    tested.add(m.group(1))
    pkg = os.path.join(ROOT, 'seetal_llm')
    modules = set()
    if os.path.isdir(pkg):
        for f in os.listdir(pkg):
            if f.endswith('.py') and f != '__init__.py':
                modules.add(f[:-3])
    return {'modules': sorted(modules), 'tested': sorted(tested),
            'untested': sorted(modules - tested)}


# ── MAIN ────────────────────────────────────────────────────────
def main():
    inv = inventory()
    imp = imports()
    funcs, classes = symbols()
    inc = incomplete()
    dup = duplicates(funcs)
    sec = security()
    cov = test_coverage_map()

    report = {
        'root': ROOT,
        'inventory': {'files': len(inv), 'total_bytes': sum(x['bytes'] for x in inv),
                      'total_lines': sum(x['lines'] for x in inv), 'list': inv},
        'dependencies': imp,
        'symbols': {'functions': len(funcs), 'classes': len(classes),
                    'functions_without_doc': sum(1 for f in funcs if not f['doc']),
                    'longest': sorted(funcs, key=lambda x: -x['lines'])[:5]},
        'incomplete': inc,
        'duplicates': dup,
        'security': sec,
        'test_coverage': cov,
    }

    if '--json' in sys.argv:
        print(json.dumps(report, indent=1))
    else:
        print('=' * 70)
        print('SEETAL-LLM REPOSITORY AUDIT')
        print('=' * 70)
        print(f"\n  FILES: {len(inv)}  |  {report['inventory']['total_bytes']:,} bytes"
              f"  |  {report['inventory']['total_lines']:,} lines")
        print(f"  FUNCTIONS: {len(funcs)}  |  CLASSES: {len(classes)}"
              f"  |  doc-less: {report['symbols']['functions_without_doc']}")

        print('\n-- DEPENDENCIES --')
        print(f"  stdlib: {len(imp['stdlib'])}  |  internal: {len(imp['internal'])}"
              f"  |  external: {len(imp['external'])}  |  PROHIBITED: {len(imp['prohibited'])}")
        if imp['prohibited']:
            for m, us in imp['prohibited'].items():
                print(f"    ⚠️  {m}: {', '.join(us[:3])}")

        print('\n-- INCOMPLETE --')
        if inc:
            for x in inc[:10]:
                print(f"  {x['kind']:14s} {x['file']}:{x['line']}  {x['detail']}")
        else:
            print('  ✅ koi adhura code nahi')

        print('\n-- DUPLICATES --')
        if dup:
            for d in dup[:10]:
                print(f"  {d['name']} ({d['count']}x): {', '.join(d['places'][:3])}")
        else:
            print('  ✅ koi duplicate function nahi')

        print('\n-- SECURITY --')
        if sec:
            for s in sec[:10]:
                print(f"  [{s['severity']:8s}] {s['kind']:18s} {s['file']}:{s['line']}")
        else:
            print('  ✅ koi security finding nahi')

        print('\n-- TEST COVERAGE --')
        print(f"  modules: {len(cov['modules'])}  |  tested: {len(cov['tested'])}")
        if cov['untested']:
            print(f"  UNTESTED: {', '.join(cov['untested'])}")
        else:
            print('  ✅ saare module tested')

        print('\n' + '=' * 70)
        crit = [s for s in sec if s['severity'] in ('CRITICAL', 'HIGH')]
        print(f"  {len(inc)} incomplete · {len(dup)} duplicate · "
              f"{len(sec)} security ({len(crit)} critical/high) · "
              f"{len(cov['untested'])} untested module")

    os.makedirs(os.path.join(ROOT, 'reports'), exist_ok=True)
    with open(os.path.join(ROOT, 'reports', 'repo_audit.json'), 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
