# Data, artifacts, and provenance

## What is in Git

English working documents, original scientific Python sources, selected aggregate result JSON files, benchmark tables, protocol views, and a source/export hash manifest. The manifest records original relative locations under symbolic `workspace/` and `empathy-context-pilot/` roots; no private storage URL or credential is needed to read these files.

`archive/` Python sources are byte-identical copies, including newline bytes. `evidence/` JSON files are **derived**: local paths are symbolic, selected large sections are omitted, and Chinese editorial passages are replaced with explicit omission notices. English explanations live in `docs/experiment-history.md`. Each view has its own exported hash and the hash of the original file. They are not executable frozen manifests.

The original files remain unchanged on the research machine. Original Chinese PDF/HTML reports and report-generating code were replaced by the English documents, rather than uploaded as duplicate reports. The current repository is an organized research snapshot, not a full machine backup.

## Local artifact map for exact replay

| Local source path, relative to the original workspace | Needed for |
|---|---|
| `research_scope_review/sources/rams/RAMS_1.0c/` | Official data and scorer |
| `research_rams_roles/data/` | Prepared examples, alignments, schedules, and manifests |
| `research_rams_roles/checkpoints/` and repetition/confirmation checkpoint paths referenced by manifests | Learned model weights |
| `research_rams_roles/results/` | Raw scores, predictions, locked selection, pair mappings, and audit records |
| `research_design2/` | Original synthetic Qwen/LoRA runs and external DREAM evaluation |
| `research_context_* /` directories | Context-training/fusion/learning/transfer experiments (each directory is separate) |
| External project `empathy-context-pilot/` | Original EPITOME splits, models, and early follow-ups |

Use each original manifest's exact paths and hashes to locate its dependencies. Aggregate views are sufficient to inspect the reported measurements; reproducing every statistic from raw outputs requires these additional files. No shared cloud bucket or downloadable trained-model release has been configured. The team can later choose storage and upload an explicit artifact bundle separately.

## Data and model provenance

- **RAMS:** author-hosted [1.0c release](https://nlp.jhu.edu/rams/). Archive SHA-256: `cbcbec6759d520afe565d065c8086925120a42609bd0ad8ed79f49f0ccd68b54`. Annotations are released under CC-BY-SA 4.0; the authors do not own the underlying news text. Download from the source and preserve its notices.
- **EPITOME:** [original paper](https://aclanthology.org/2020.emnlp-main.425/) and the original local project provenance. Its support-dialogue text is not redistributed here.
- **DREAM:** external reading-comprehension retention benchmark in `research_design2`; consult its archived evaluation protocol and original data source. Its text and model responses are not redistributed here.
- **Synthetic role questions:** generator code is archived. Generated examples, splits, and hashes belong to their particular protocols; do not regenerate a different split and call it the original evaluation.
- **Models:** DistilBERT for current RAMS, Qwen-family generative models for historical stages. Download weights separately and retain their upstream licenses and immutable revisions/hashes. Names alone are insufficient provenance.

No project-wide open-source license has been chosen. This repository is private for collaboration; existing third-party materials retain their own terms.

## Status and timing

The original master TEST selection lock is `research_rams_roles/results/causal_dev_selection_freeze.json`, SHA-256 `1312c0c4cab98af967464ef06b01dd439b4f620e8571fe0940e01887bfa6f2d5`. It was created before the original TEST model forwards. Later error reproduction is post-hoc; lexical masking is a DEV-only diagnostic. Those distinctions remain even when a later audit verifies the implementation. An audit PASS does not turn a failed scientific hypothesis into a success.
