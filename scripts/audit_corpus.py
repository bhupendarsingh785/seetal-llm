#!/usr/bin/env python3
"""Audit local text files without approving them for training."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seetal_llm.data import audit_text_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--output", default="reports/corpus_audit.json")
    args = parser.parse_args()
    reports = [audit_text_file(path) for path in args.files]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    print(f"Report saved: {out}")


if __name__ == "__main__":
    main()
