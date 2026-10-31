# Related work and novelty

The project is an empirical interpretability study using established methods. Its strongest current contribution is the controlled combination of full-task evaluation, role-query interventions, cross-story controls, and explicit error reproduction. It is **not** the first use of question-based extraction, role representations, or causal intervention.

| Reference | Relevance | What we do and do not claim |
|---|---|---|
| [RAMS / Multi-Sentence Argument Linking](https://aclanthology.org/2020.acl-main.718/) | Human-annotated event arguments | We use the released task; the dataset is not our contribution |
| [EEQA](https://aclanthology.org/2020.emnlp-main.49/) | Event extraction as question answering | We adapt the formulation, rather than inventing it |
| [PAIE](https://aclanthology.org/2022.acl-long.466/) | Prompt-based extraction and matching multiple arguments | Our small two-slot head borrows the unordered-assignment idea; it is not a PAIE benchmark reproduction |
| [BERTering RAMS](https://aclanthology.org/2020.blackboxnlp-1.1/) | Analysis of language-model representations for RAMS | Representation analysis on this task already exists |
| [Binding and entity representations](https://arxiv.org/abs/2310.17191) | Separating entities from their contextual roles | Motivates a question; our whole-state patch does not isolate an abstract binding variable |
| [Towards Best Practices of Activation Patching](https://arxiv.org/abs/2309.16042) | Intervention design and measurement | Motivation for multiple controls, natural baselines, and careful metrics |
| [Causal abstraction](https://sail.stanford.edu/blog/causal-abstraction/) | Relating interventions to proposed high-level variables | Our evidence is a bounded functional intervention, not a completed causal abstraction proof |
| [EPITOME](https://aclanthology.org/2020.emnlp-main.425/) | Human labels of empathy expressions | Source of the original application, not an objective measure of mental-state understanding |
| [Context in empathy detection](https://aclanthology.org/2023.eacl-main.123/) | Challenges for interpreting context sensitivity | Context-label benefits and contextual reasoning need separate measurements |

## How this relates to larger interpretability programs

[OpenAI's concept extraction work](https://openai.com/index/extracting-concepts-from-gpt-4/) and [DeepMind's Gemma Scope 2](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/) provide feature-oriented tools at larger scale. [Anthropic's circuit tracing work](https://www.anthropic.com/research/tracing-thoughts-language-model) studies paths through a model's computation. These programs have broader model access and infrastructure; our present study tests a narrow, measurable task and a bounded intervention. It does not produce a complete feature dictionary or circuit map.

The [Goodfire “Already Clean” essay](https://already-clean.goodfire.com/) motivates attention to structure already present in native representations. It is not evidence that our selected token state uniquely represents semantic roles. Our controls and task results must stand independently of that framing.

## Publication assessment

Algorithmic novelty is low. Current empirical novelty is modest and needs a closer comparison against event-extraction representation analysis and causal debiasing work, including [causal prompt debiasing](https://arxiv.org/abs/2210.01561) and [PAIE-DPE](https://github.com/linmou/PAIE-DPE). The observed task F1 is a local baseline, not a state-of-the-art result.

A stronger research claim would require an alternative explanation ruled out prospectively, replication across wording and replacement-story choices, a second suitable backbone, and transparent competence/coverage/error analysis. A method-improvement paper would additionally need a practical improvement on unseen data without harming established capability. None of those future outcomes is guaranteed. A careful negative or boundary result may still be useful if its scope and evidence are strong.
