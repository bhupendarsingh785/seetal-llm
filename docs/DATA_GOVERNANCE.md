# Data Governance and Corpus Readiness

## 1. Current bundled data assessment

The audit of this ZIP found:
- `data/corpus.txt`: 1,294 characters.
- `data/corpus-big.txt`: 550,994 characters.
- The larger corpus contains conversational/specification-like material and should not be assumed to be a general web/books/science corpus.
- The ZIP does not include a source registry, per-document license, source URL/DOI, collection timestamp, permission evidence or contamination report.

Therefore both files are **UNVERIFIED** for production pretraining. They may be used for controlled software tests, but not represented as a rights-cleared foundation corpus.

Run:
```bash
python scripts/audit_corpus.py data/corpus.txt data/corpus-big.txt
```

## 2. Required record format

Use JSONL, one document per line:
```json
{
  "text": "document text",
  "source": "publisher-or-dataset-id",
  "source_id": "stable-document-id",
  "source_uri": "https://...",
  "license": "CC-BY-4.0",
  "license_evidence": "license page or agreement reference",
  "collected_at": "2026-12-23T00:00:00Z",
  "language": "hi",
  "domain": "education",
  "split_group": "book-or-domain-id"
}
```

Do not treat this example as a blanket legal conclusion: verify the exact dataset version, source terms, attribution and downstream redistribution obligations. `unknown`, missing or incompatible license is a quarantine state, not an implicit permission.

## 3. Pipeline stages

1. `raw/`: immutable original bytes and source metadata.
2. `extracted/`: extraction output with extractor version and errors.
3. `normalized/`: Unicode NFC, whitespace policy, language/script tags.
4. `filtered/`: quality, spam, boilerplate, PII, secrets, malware and policy filters.
5. `deduplicated/`: exact hash + near-duplicate/minhash/simhash; preserve lineage.
6. `reviewed/`: license and high-risk samples reviewed.
7. `splits/`: train/validation/test assigned at document or source-group level.
8. `tokenized/`: immutable tokenizer revision and token counts.
9. `packed/`: deterministic training shards and packing metadata.

Never split adjacent chunks of the same document across train and validation. This leaks content and inflates validation scores.

## 4. Mixture design

Create a target mixture by language, domain, source quality and task type. Do not let raw volume alone determine mixture weights. Track:
- language/script and code-switching;
- educational, scientific, technical, conversational and code domains;
- document quality and source reliability;
- duplication and boilerplate rate;
- license category and allowed purpose;
- safety/PII review state.

For Hindi and Indic coverage, measure script-specific tokenizer fertility, code-switching, named entities, transliteration, dialects and factual QA—not only character count.

## 5. Data security and legal controls

- Maintain an allowlist of approved sources and licenses.
- Keep secrets, credentials and private personal data out of the corpus.
- Respect site terms, robots policies, API limits and access restrictions.
- Do not bypass paywalls, authentication, technical controls or dataset access restrictions.
- Obtain explicit consent for voice/biometric data and sensitive recordings.
- Preserve opt-out/deletion lineage where legally required.
- Maintain a takedown process and dataset-to-checkpoint lineage.
- Record data retention and access controls.

The source-code license does not license the bundled or future data.
