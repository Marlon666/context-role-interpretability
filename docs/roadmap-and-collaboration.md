# Next study and team workflow

## Priority: role meaning versus familiar wording

**Proposed, not run:** Can a trained model's role-query state control the same role across meaning-preserving question wordings it did not see during training?

This is a narrower and more defensible question than “Does the model understand people?” Current interventions may transfer lexical role identity or an answer-type cue. Removing a replacement story did not cleanly resolve this. Natural paraphrases with matched training and controls address the ambiguity more directly.

### Design to finalize before the next run

1. Select a prespecified set of frequent roles with enough source-disjoint examples. Create several equivalent question forms per role, including forms without the canonical role token. Hold out whole wording families, not random individual sentences.
2. Two researchers check the small wording inventory for equivalence and ambiguity before seeing model outputs. Do not require large-scale manual relabeling. Preserve the official argument spans unless a question is genuinely ambiguous; log exclusions in advance.
3. Train a canonical-wording model and a mixed-wording model with the same examples, initialization seeds, total updates, and comparable token budgets. Include mismatched-role wording and same-role wording controls. Exact role-slot/mask matching must be preserved or redesigned prospectively; the current eight-token role field cannot silently truncate longer questions.
4. Establish unmodified accuracy on the new wording **before** interpreting a failed intervention. If a model cannot answer the new question, a failed patch cannot distinguish missing semantics from ordinary task failure.
5. Compare natural and patched outputs across wording families, same versus different roles, and matched replacement stories. Keep both-correct and all-eligible results separate. Include error reproduction, repair, random norm-matched changes, and overlap sensitivity.

### Draft continuation rules

These are planning thresholds, **not already registered historical gates or official course standards**. Freeze them after a power/coverage check on development data and before the new evaluation is opened.

| Question | Proposed metric / rule |
|---|---|
| Does wording training help on new wording? | Held-out-wording full-task F1 improves by at least 3 absolute points over canonical-only training; paired source-cluster 95% CI for the difference excludes zero |
| Does familiar-wording performance degrade? | Lower bound of paired F1 difference is above -2 absolute points |
| Is a transfer comparison interpretable? | At least 100 both-correct directed cases from at least 30 source groups; report their fraction of all eligible cases |
| Does the intervention carry role-specific information? | Target-answer success exceeds both same-role and norm-matched random controls by at least 20 points, with positive paired CI, replicated across three seeds |
| Does meaning survive wording changes? | Same-role transfer across held-out wording is within a prespecified 5-point noninferiority bound of within-wording transfer, while different-role controls switch appropriately |
| When to stop a claim? | Insufficient natural competence or support: no semantic conclusion. Training benefit without causal specificity: report robustness only. Effects restricted to canonical tokens: retain a lexical/task-identity account. |

Use a prospectively fixed source-disjoint evaluation pool. Existing official TEST has already been inspected and cannot be reused as an untouched selection set. If new data are unavailable, label further RAMS analyses exploratory, or define a new untouched evaluation protocol without claiming it erases earlier exposure. Confidence intervals over a fixed bank should not be described as generalization over all replacement stories.

## Division of work

| Workstream | Technical researcher | Sociology researcher | Joint deliverable |
|---|---|---|---|
| Define the target | Map roles to labels and implement extraction | Identify ambiguous social-role meanings and misleading interpretations | Short operational definition with positive/negative examples |
| Wording controls | Build templates, check tokenization/masks and leakage | Draft equivalent wordings; check reporter versus experiencer and role/identity distinctions | Versioned wording inventory and exclusion rules |
| Experiments | Training, interventions, automated metrics, artifact hashes | Review whether comparisons answer the stated question; examine a small blinded error sample | Preregistered experiment issue and result table |
| Analysis | Confidence intervals, error breakdowns, control comparisons | Alternative explanations, construct validity, and readable conclusions | Evidence/claim table including failures |
| Writing | Methods, computation, reproducibility | Motivation, literature framing, limitations | A jointly reviewed report; both understand and own the conclusions |

The sociology contribution is research design and validity, not merely labeling everything or proofreading. Both researchers should understand the model inputs, the intervention, and the denominators.

## Four-week working outline

- Week 1: reproduce the existing CPU checks, review the current evidence, finalize wordings/splits/metrics, and run a small feasibility check.
- Week 2: matched three-seed training and natural-performance evaluation; decide whether intervention testing is interpretable.
- Week 3: frozen intervention tests, controls, error analysis, and one targeted follow-up only if a specific ambiguity remains.
- Week 4: independent reproduction of the main table, figures, limitations, and joint writing.

Use the local RTX 5090 for the current six-layer model. A second, deeper encoder would test backbone dependence but changes capacity, optimization, and possibly tokenization; tune on DEV with a matched budget and report competence differences. It is not guaranteed to improve causal specificity. Cloud or larger models become worthwhile only after the smaller wording experiment supplies a clear hypothesis.

## Collaboration in GitHub

Open one experiment issue using the supplied template before running it. Make a branch per change, attach the exact command/config/commit and result hashes, and review through a pull request. Keep historical outputs immutable. Track actual human and AI contributions. Store data/weights outside Git and record their version and checksum in an artifact manifest.
