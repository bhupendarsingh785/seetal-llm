#!/usr/bin/env python3
"""build_open_corpus.py — open-source data se SEETAL ka training corpus banao.

Arjun: *"open source platform se ya GitHub main research karke hamain
trening karni hai apne system ki"*

## Data (dono HuggingFace par public, license clear)

| dataset | license | kya | kitna |
|---|---|---|---|
| `mgks/hindi-text-corpus-24M-cleaned` (sample.parquet) | CC BY-NC 4.0 | Hindi paragraphs | 8,029 docs · 1.69M chars |
| `findnitai/english-to-hinglish` (hinglish_upload_v1.json) | Apache-2.0 | Hinglish sentences | 189,102 · 8.9M chars |

**License note:** CC BY-NC = research/non-commercial. SEETAL research hai —
theek. Commercial use se pehle us part ko hatao ya badlo.

## Kya karta hai

1. download (curl — HF allowlisted hai)
2. clean: strip, min length, dedupe (hash)
3. **document-level split** — train / val (90/10, deterministic seed)
4. `data/corpus-open.txt` + `data/corpus-open-val.txt` likho

## Chalane ka tarika

    python3 scripts/build_open_corpus.py            # corpus banao
    python3 scripts/build_open_corpus.py --dry      # sirf naapo

Data git me NAHI jaata (DATA-RULE: data/ gitignored hai).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "open-raw")
OUT_TRAIN = os.path.join(ROOT, "data", "corpus-open.txt")
OUT_VAL = os.path.join(ROOT, "data", "corpus-open-val.txt")

HINDI_PARQUET = ("https://huggingface.co/datasets/mgks/hindi-text-corpus-24M-cleaned"
                 "/resolve/main/sample.parquet")
HINGLISH_JSONL = ("https://huggingface.co/datasets/findnitai/english-to-hinglish"
                  "/resolve/main/hinglish_upload_v1.json")

MIN_LEN = 20          # isse chhota line = kachra
MAX_HINGLISH = 60000  # 189k me se itna (deterministic slice)
VAL_FRAC = 0.10


def _download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"  download: {os.path.basename(dest)} ...")
    # urllib (stdlib) — subprocess/curl ki zaroorat nahi
    with urllib.request.urlopen(url, timeout=600) as r, open(dest, "wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    return dest


def load_hindi():
    import pandas as pd
    p = _download(HINDI_PARQUET, os.path.join(RAW, "hindi_sample.parquet"))
    df = pd.read_parquet(p)
    return [str(t).strip() for t in df["text"].tolist()]


def load_hinglish():
    p = _download(HINGLISH_JSONL, os.path.join(RAW, "hinglish.json"))
    out = []
    with open(p, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= MAX_HINGLISH:
                break
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = (d.get("translation") or {}).get("hi_ng", "")
            t = str(t).strip()
            if t:
                out.append(t)
    return out


def clean(docs):
    """strip + min length + exact dedupe (hash)."""
    seen = set()
    out = []
    for d in docs:
        d = " ".join(d.split())
        if len(d) < MIN_LEN:
            continue
        h = hashlib.md5(d.encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append(d)
    return out


def main():
    dry = "--dry" in sys.argv
    print("1. load")
    hi = clean(load_hindi())
    ng = clean(load_hinglish())
    print(f"   hindi   {len(hi):6d} docs  {sum(map(len, hi)):>10,} chars")
    print(f"   hinglish{len(ng):6d} docs  {sum(map(len, ng)):>10,} chars")

    # document-level split — har doc poora train ya poora val me
    docs = [("hi", d) for d in hi] + [("ng", d) for d in ng]
    train, val = [], []
    for i, (_k, d) in enumerate(docs):
        # deterministic: hash se
        h = int(hashlib.md5(d.encode("utf-8")).hexdigest()[:8], 16)
        (val if (h % 1000) < VAL_FRAC * 1000 else train).append(d)

    print(f"2. split: train {len(train)} docs · val {len(val)} docs")
    if dry:
        return 0
    os.makedirs(os.path.dirname(OUT_TRAIN), exist_ok=True)
    with open(OUT_TRAIN, "w", encoding="utf-8") as fh:
        fh.write("\n".join(train) + "\n")
    with open(OUT_VAL, "w", encoding="utf-8") as fh:
        fh.write("\n".join(val) + "\n")
    print(f"3. likha: {OUT_TRAIN} ({os.path.getsize(OUT_TRAIN):,} B)")
    print(f"          {OUT_VAL} ({os.path.getsize(OUT_VAL):,} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
