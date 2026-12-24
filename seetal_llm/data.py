"""Dataset provenance and audit utilities.

The legacy plain-text corpus is treated as UNVERIFIED until its source,
license and collection method are recorded. No data is uploaded or fetched.
"""
from __future__ import annotations


# Public API — kya bahar se use ho sakta hai
__all__ = [
    'audit_text_file',
    'build_manifest',
    'sha256_file',
    'validate_jsonl_record',
]


import hashlib
import json
from pathlib import Path
from collections import Counter


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_text_file(path):
    path = Path(path)
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    counts = Counter(lines)
    duplicates = sum(n - 1 for n in counts.values() if n > 1)
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "characters": len(text),
        "lines_nonempty": len(lines),
        "unique_nonempty_lines": len(counts),
        "duplicate_line_count": int(duplicates),
        "duplicate_line_fraction": float(duplicates / len(lines)) if lines else 0.0,
        "license_status": "UNVERIFIED",
        "training_approved": False,
        "warning": "Record source, license, collection date and permitted use before training.",
    }


def validate_jsonl_record(record, line_number=None):
    required = ("text", "source", "license")
    missing = [key for key in required if not str(record.get(key, "")).strip()]
    if missing:
        where = f" at line {line_number}" if line_number else ""
        raise ValueError(f"missing required metadata{where}: {', '.join(missing)}")
    if not str(record["text"]).strip():
        raise ValueError("text must not be empty")
    if str(record["license"]).strip().lower() in {"unknown", "unspecified", "none"}:
        raise ValueError("license must be verified before training")
    return record


def build_manifest(input_jsonl, output_jsonl, *, min_chars=40):
    """Validate, exact-deduplicate and write a clean JSONL manifest.

    Required fields: text, source, license. Optional: language, domain, source_id.
    Near-deduplication and legal review must be handled in a separate pipeline.
    """
    seen = set()
    kept = rejected = duplicate = 0
    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(input_jsonl, encoding="utf-8") as src, open(output_jsonl, "w", encoding="utf-8") as dst:
        for line_number, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                record = validate_jsonl_record(json.loads(line), line_number)
                text = str(record["text"]).strip()
                if len(text) < min_chars:
                    rejected += 1
                    continue
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if digest in seen:
                    duplicate += 1
                    continue
                seen.add(digest)
                clean = dict(record)
                clean["text"] = text
                clean["content_sha256"] = digest
                dst.write(json.dumps(clean, ensure_ascii=False) + "\n")
                kept += 1
            except (ValueError, json.JSONDecodeError):
                rejected += 1
    return {"kept": kept, "rejected": rejected, "exact_duplicates": duplicate,
            "output": str(output_jsonl)}
