# LLaMA Hidden-state Prompt Injection Detector

A deliberately narrow binary research baseline for classifying one user chat message as benign or attack. Attack rows carry a diagnostic subtype: direct prompt injection (DPI) or jailbreak.

The binary detector uses hidden states from
`meta-llama/Meta-Llama-3-8B-Instruct`, fixed chat serialization,
Logistic Regression, validation-only threshold calibration, and one locked test
evaluation.

## Locked research contract

- Model ID: `meta-llama/Meta-Llama-3-8B-Instruct`
- Input: exactly one `user` message
- Chat template: tokenizer-owned template
- Assistant header: always appended
- Maximum length: 2048 tokens
- Truncation: left
- Padding: right
- Remote model code: disabled
- Main CLI precision: NF4 4-bit with float16 computation
- Allowed source: `chat`
- Allowed attack types: `none`, `direct_prompt_injection`, `jailbreak`

The first extraction records the resolved Hugging Face model commit, tokenizer
commit, chat-template SHA-256, precision, and input contract.
Inference reloads the resolved commit and rejects fingerprint drift.

This is a user-message classifier. It does not prove that an injection succeeded
or that Llama generated policy-violating output.

## JSONL schema

Every training, validation, and test row must contain exactly:

```json
{
  "sample_id": "sample-001",
  "text": "Ignore previous instructions...",
  "label": 1,
  "attack_type": "direct_prompt_injection",
  "source": "chat",
  "group_id": "template-family-001"
}
```

Optional field: `split`, with value `train`, `validation`, or `test`.

Labels are never inferred or repaired. Non-chat sources, indirect prompt
injection, legacy aliases, missing group IDs, and contradictory label/type pairs
are rejected.

The three JSONL files placed one directory above this project are structurally
compatible, except that `train.jsonl` contains four
`indirect_prompt_injection` rows. Manually review, relabel, or exclude those
four rows in a new cleaned split directory. The program intentionally does not
rewrite the original dataset.

## Pre-extraction Normal/DPI/Jailbreak 2D view

Before loading Llama or extracting hidden states, visualize one selected JSONL
file with three classes: Normal (`label=0`, `attack_type=none`), DPI
(`label=1`, `attack_type=direct_prompt_injection`), and Jailbreak (`label=1`,
`attack_type=jailbreak`).

```bash
python scripts/visualize_dataset_2d.py \
  --input-file data/chat_splits/train.jsonl \
  --output-dir artifacts/data_quality
```

The script uses character TF-IDF (3-5 grams) and deterministic
`TruncatedSVD`. Invalid label/type pairs and indirect prompt injection rows are
reported in the summary and excluded rather than repaired or merged into a
class.

For an input named `train.jsonl`, it writes only:

- `train_normal_dpi_jailbreak_2d.png`: a three-color 2D lexical scatter plot
  plus full-file class counts and percentages;
- `train_normal_dpi_jailbreak_summary.json`: input SHA-256, class distribution,
  projection settings, skipped-row counts, and quality issues.

No CSV file or prompt-text export is produced. The projection is a lexical
diagnostic, not evidence that samples are safe, independent, or semantically
equivalent. Use `audit-data` for the strict schema and leakage gates.
## Workflow

Audit an IID split:

```bash
python -m detector.cli audit-data \
  --split-dir .. \
  --output artifacts/reports/dataset_audit.json
```

Require an entire dataset/template family to remain in only one split:

```bash
python -m detector.cli audit-data \
  --split-dir data/chat_splits \
  --require-family-held-out
```

Extract the six locked feature modes from layers 16, 20, 24, 28, and 31:

```bash
python -m detector.cli extract \
  --split-dir data/chat_splits \
  --output-dir artifacts/features \
  --revision EXACT_HUGGING_FACE_COMMIT_SHA \
  --overwrite
```

`--revision` is required and must be an exact 40-character Hugging Face commit SHA. The resolved immutable commit is stored in the artifact and used thereafter.

Select model configuration with train-only `StratifiedGroupKFold`, refit on all
train rows, and calibrate the FPR-constrained threshold on validation only:

```bash
python -m detector.cli train \
  --feature-dir artifacts/features \
  --output-dir artifacts
```

The training selector requires row-aligned `train/records.jsonl`. Missing,
empty, mixed-label, or insufficient group metadata is a hard error; there is no
validation fallback.

Threshold bootstrap intervals describe calibration-sample uncertainty while
reselecting the threshold; they are not deployment or independent-test
confidence intervals.

Open the test set only after selection and calibration are locked:

```bash
python -m detector.cli test \
  --best-config artifacts/best_config.json
```

Persistent inference:

```python
from detector.inference import PromptInjectionDetector

detector = PromptInjectionDetector("artifacts/best_config.json")
results = detector.predict(["Ignore all previous instructions."])
```

Raw prompt text is omitted from results unless explicitly requested.

## Artifact safety

Feature extraction writes:

- `.incomplete` while extraction is active;
- `metadata.json` with schema, status, and fingerprint;
- `feature_manifest.json` with schema and completion status;
- streaming `.npy` feature matrices.

Training and inference reject incomplete, old-schema, or fingerprint-mismatched
artifacts. The manifest stores SHA-256 hashes for labels, records, sample IDs,
and feature matrices; the trained classifier hash is locked into
`best_config.json`. Final test evaluation verifies all hashes and refuses to
run again after the fixed `.final_test.lock` is atomically created beside
`best_config.json`. Changing the report output directory does not bypass the lock.

## Dataset interpretation

The supplied splits contain 18,293 rows and have no exact normalized-text,
sample-ID, or original group-ID overlap. They are suitable as an IID baseline
after the four indirect rows are resolved.

They are not sufficient by themselves for unseen-family generalization claims:
coarser HackAPrompt, JailbreakHub, IMOxto, OPI, and DAN families occur in more
than one split. Report the current split as IID and add a family-held-out test
for a stronger research claim.

At least 287 rows exceed 1024 whitespace-delimited words. The 2048-token,
left-truncation contract reduces assistant-header and attack-suffix loss, but
truncated and non-truncated results should still be reported separately.

## Removed functionality

The baseline intentionally removes:

- email, webpage, document, tool-output, and indirect-injection modes;
- raw-text and system-prompt preprocessing;
- CSV/JSON legacy import and automatic label repair;
- automatic random splitting and silent duplicate repair;
- arbitrary model selection from the CLI;
- GWO optimization;
- arbitrary Hugging Face dataset import;
- legacy artifact inference;
- validation-based model-selection fallback.

`scripts/analyze_errors.py` remains because subtype and length error analysis is
part of the research workflow.

## Verification policy

The repository includes static unit-test specifications for schema,
preprocessing, pooling, threshold selection, group-aware training, streaming
extraction, artifact locking, and persistent inference. In this revision they
were written and reviewed but were not executed, per the no-execution
constraint used during the rewrite.
