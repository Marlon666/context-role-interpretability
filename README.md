# Context and Role Interpretability

**Research question:** When a neural model answers a question about an event, what internal information determines which participant it selects?

This private collaboration repository contains our research code, measured benchmarks, unsuccessful experiments, and next-study plans. The project began with empathy-expression classification and now uses event argument extraction to give “who did what” a testable definition. Snapshot: **31 October 2026**.

## November 1 wording experiment

On 1,605 development queries covering eight roles, changing a single role word reduced mean exact span F1 from 45.29 to 31.22 across three trained models. Restoring the canonical role state at block 2 recovered F1 to 45.44. Matched random changes averaged 31.01. The study used the previously inspected development split and a known canonical reference. [Experiment, audit and Chinese review report](docs/wording-study-2026-11-01.md)

## October 31 baseline

After training DistilBERT on RAMS, replacing its internal states at the role-question positions can make it answer a different role question, even when the replacement states come from another story. **This transfers question-conditioned behavior, including mistakes. It is not an automatic repair method or proof of humanlike understanding.**

| Measurement | Observed result | What the number means |
|---|---:|---|
| Full-task TEST F1 | **45.56%** | Mean across three trained seeds; exact argument span and role, all official events |
| Same training without the role input | 22.41% F1 | Role information matters for the task |
| Frozen encoder, trained span head | 1.32% F1 | A weak matched-budget baseline, not an optimized probe |
| Cross-story intervention: selected cases | 96.1–98.2% target-answer success | Only cases where the unmodified model already answers both role questions correctly |
| Cross-story intervention: all eligible cases | 40.0–43.2% target-answer success | Close to asking the target question normally; no general accuracy gain |
| Reproduction of a nonempty wrong target answer | 89.4–92.7% | Interventions often reproduce the model's mistake; repair is only 2.3–3.6% |
| Remove parts of the replacement story | Both controls fail the preset preservation criterion | Role words retain substantial influence, but do not preserve the full measured effect |

The selected cases above comprise only **18–21%** of the eligible cross-story TEST comparisons. They are not 96–98% accuracy on RAMS. See [benchmark definitions and denominators](docs/benchmarks.md).

## Start here

1. [Research overview](docs/research-overview.md): the question, the internal intervention, and what it can establish.
2. [Benchmark report](docs/benchmarks.md): measured results, failure criteria, uncertainty, and evidence links.
3. [Research history](docs/experiment-history.md): every major stage, including failed and unrun ideas.
4. [Reproduction guide](docs/reproduction.md): CPU checks, a fresh TRAIN/DEV run, and limits of historical replay.
5. [Next study and division of work](docs/roadmap-and-collaboration.md).
6. [Methods and related work](docs/methods.md), [references and novelty](docs/related-work.md), [course alignment](docs/course-alignment.md).

## Repository map

| Path | Contents |
|---|---|
| `archive/workspace/research_rams_roles/` | Original current-study training, intervention, and verification code |
| `archive/workspace/` | Earlier generative-model, repair, probing, and context-learning experiments |
| `archive/empathy-context-pilot/` | Initial empathy pilot and its follow-ups |
| `benchmarks/` | Compact machine-readable results and tables |
| `evidence/` | English derivative views of original aggregate results and protocols |
| `manifests/export_provenance.json` | Original and exported file hashes; exclusions and transformations |
| `configs/` | A template for a **new** TRAIN/DEV experiment |
| `tools/` | Setup, validation, and fresh-run entry points |
| `.github/` | Experiment/PR templates and CPU-only repository checks |

Original scientific Python files are preserved byte for byte. Evidence JSON files are explicitly labeled **derivative views**: local paths are replaced and Chinese editorial passages are omitted in favor of the English documents. Their original hashes identify the local originals; they are not hashes of the edited views. Some historical summaries say “pending audit”; later, separately exported verification records contain the final audit verdict.

## Quick check

```bash
python tools/validate_repository.py
```

This uses only the Python standard library. For mathematical checks and training, install the research dependencies and follow the [reproduction guide](docs/reproduction.md). Existing results do not require a GPU to read.

**Not included in Git:** downloaded datasets, pretrained or trained weights, raw prediction texts/logits, caches, and machine-specific report binaries. They remain in the original local research workspace. See [artifact handling](docs/artifacts-and-data.md); this repository is a collaboration snapshot, not a complete backup of all experiment bytes.

The next study compares canonical-only training with training on multiple expressions for each role, then evaluates held-out wording families. The November 1 diagnostic used the existing checkpoints.

## December 4 final project materials

[Final experiments, verification and English report for author review](final/README.md). The report compares two encoders trained on RAMS, tests both on WikiEvents without adaptation, and measures how the effect of a familiar role word changes with intervention depth. The revised report illustrates the extraction model and the transfer between articles, and compares recipient descriptions with direct questions for both encoders. The code package includes CPU checks on anonymous aggregate counts.
